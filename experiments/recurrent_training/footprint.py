"""Process accounting for local MLX benchmarks. Logical pages are reported separately.

Darwin's process-attributed disk bytes can stay zero for a warm filesystem.
These counters cannot distinguish controller cache hits from NAND transfers.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys


def snapshot():
    """Sample only the current worker. Unsupported platforms return no counters."""
    if sys.platform != "darwin":
        return {}
    import ctypes as c
    # sys/resource.h, struct rusage_info_v4. Keep the complete fixed ABI
    # including unused fields so the OS has the expected output buffer.
    class Usage(c.Structure):
        _fields_ = [
            ("uuid", c.c_uint8 * 16),
            ("cpu_times_and_wakeups", c.c_uint64 * 4),
            ("pageins", c.c_uint64), ("wired_size", c.c_uint64),
            ("resident_size", c.c_uint64), ("phys_footprint", c.c_uint64),
            ("process_times_and_children", c.c_uint64 * 8),
            ("diskio_bytesread", c.c_uint64), ("diskio_byteswritten", c.c_uint64),
            ("qos_and_system_time", c.c_uint64 * 9),
            ("logical_writes", c.c_uint64), ("lifetime_max_phys_footprint", c.c_uint64),
            ("other", c.c_uint64 * 6),
        ]

    try:
        query = c.CDLL(None).proc_pid_rusage
    except (OSError, AttributeError):
        return {}
    query.argtypes = [c.c_int, c.c_int, c.POINTER(Usage)]
    query.restype = c.c_int
    out = Usage()
    if query(os.getpid(), 4, c.byref(out)) != 0:
        return {}
    return {name: int(getattr(out, name)) for name in (
        "phys_footprint", "lifetime_max_phys_footprint", "resident_size", "pageins",
        "diskio_bytesread", "diskio_byteswritten", "logical_writes")}


def span(before, after):
    """Counters for an interval, plus absolute memory at its endpoints."""
    if not before or not after:
        return {}
    result = {k: after[k] - before[k] for k in
              ("diskio_bytesread", "diskio_byteswritten", "logical_writes", "pageins")}
    for k in ("phys_footprint", "resident_size"):
        result[k + "_start"] = before[k]
        result[k + "_end"] = after[k]
    result["lifetime_max_phys_footprint"] = after["lifetime_max_phys_footprint"]
    return result


class UncachedPages:
    """Darwin stress test on private copies of the worker's one-expert files.

    This changes just the file reader in an isolated measurement process.
    F_NOCACHE is per descriptor. No global cache purge or model changes.
    The extra host buffer and Python loads make this unsuitable as a
    measurement of ordinary serving speed.
    """
    block = 1024 * 1024

    def __init__(self, store, directory):
        if sys.platform != "darwin":
            raise OSError("the uncached reader requires macOS")
        import fcntl
        import hashlib
        import tempfile
        import threading
        self.lock = threading.Lock()
        self.files = {}
        self.calls = self.total = 0
        directory = Path(directory)
        directory.mkdir(exist_ok=False)
        for name, ids in store._cluster_manifest.clusters.values():
            if len(ids) != 1:
                raise ValueError("uncached audit needs one page per expert")
            source = (Path(store.ssd_dir) / name).resolve()
            # Unlinked temporary files keep unrelated readers and file
            # indexing out of the experiment. The descriptor owns the file.
            private = tempfile.TemporaryFile(dir=directory, buffering=0)
            self.files[source] = private
            digest = hashlib.sha256()
            with source.open("rb") as reader:
                fcntl.fcntl(private, fcntl.F_NOCACHE, 1)
                while buf := reader.read(self.block):
                    digest.update(buf)
                    if private.write(buf) != len(buf):
                        raise OSError("short write to private expert file")
                os.fsync(private.fileno())
            if hashlib.sha256(self.read(private).getbuffer()).digest() != digest.digest():
                raise OSError("inconsistent private expert page")

    @classmethod
    def read(cls, src):
        import io
        stream = io.BytesIO()
        while buf := os.pread(src.fileno(), cls.block, stream.tell()):
            stream.write(buf)
        stream.seek(0)
        return stream

    def close(self):
        for f in self.files.values():
            f.close()

    def __call__(self, path):
        import mlx.core as mx
        with self.read(self.files[Path(path).resolve()]) as stream:
            tensors = mx.load(stream, format="safetensors")
            with self.lock:
                self.calls += 1
                self.total += stream.getbuffer().nbytes
            return tensors

    def stats(self):
        with self.lock:
            return dict(uncached_calls=self.calls, uncached_file_bytes=self.total)
