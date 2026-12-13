"""Check the packaged training data and exact train/validation window overlap.

Candidate hashes only accelerate the search. A match requires token equality
at every position, including the last target. No validation loss is accessed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .train import ROOT, validation_rows
else:
    from train import ROOT, validation_rows


def verify_files(data):
    checked = []
    for line in (data / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if not name.startswith(("shards/pretrain/", "tokenizer/")):
            continue
        path = data / name
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            while part := fh.read(8 * 1024 * 1024):
                hasher.update(part)
        if hasher.hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {name}")
        checked.append((name, expected))
    return dict(checked)


def keys(tokens, start, count, width):
    # Two unaligned groups of 8 bytes, including the final token.
    item = tokens.dtype.itemsize
    if width * item < 16:
        raise ValueError("use validation windows of at least 16 bytes")
    def words(byte):
        return np.ndarray((count,), dtype="<u8", buffer=tokens,
                          offset=start * item + byte, strides=(item,))
    a = words(0) * np.uint64(11400714819323198485)
    b = words(width * item - 8) * np.uint64(14029467366897019727)
    return a ^ b


def exact_matches(windows, paths, dtype, span=None):
    """Exclude a row on any contiguous span match at ANY offset in either corpus.

    The bitset only filters candidates. A byte-for-byte check is mandatory
    after the hash lookup, including when many spans share the same endpoints.
    """
    width = span or windows.shape[1]
    if width < 1 or (hasattr(windows, "shape") and width > windows.shape[1]):
        raise ValueError("span is wider than the sampled validation window")
    candidates, found = collections.defaultdict(list), set()
    bits = 24 if span else 18
    occupied = np.zeros(1 << bits, dtype=np.uint64)
    for i, row in enumerate(windows):
        if len(row) < width:
            continue
        hashes = keys(row, 0, len(row) - width + 1, width)
        np.bitwise_or.at(occupied, hashes >> (64 - bits), np.uint64(1) << (hashes & 63))
        for offset, k in enumerate(hashes):
            candidates[int(k)].append((i, offset))
    stride = 1 << 19
    for path in paths:
        tokens = np.memmap(path, dtype=dtype, mode="r")
        limit = len(tokens) - width + 1
        for start in range(0, limit, stride):
            hashes = keys(tokens, start, min(stride, limit - start), width)
            possible = occupied[hashes >> (64 - bits)] & (np.uint64(1) << (hashes & 63))
            for offset in np.flatnonzero(possible):
                k = int(hashes[offset])
                for i, left in candidates.get(k, ()):
                    pos = start + int(offset)
                    if i not in found and np.array_equal(tokens[pos:pos+width], windows[i][left:left+width]):
                        found.add(i)
                if k in candidates and all(i in found for i, _ in candidates[k]):
                    del candidates[k]
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--dev", type=int, default=64)
    parser.add_argument("--confirm", type=int, default=128)
    parser.add_argument("--overlap-span", type=int, help="Reject windows sharing even one exact span of this length")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from chronos.data.shards import manifest_dtype
    dtype = np.dtype(manifest_dtype(args.data / "shards"))
    checked = verify_files(args.data)
    shards = args.data / "shards/pretrain"
    paths = sorted((shards / "train").glob("*.bin"))
    valid = sorted((shards / "valid").glob("*.bin"))
    assert paths and valid
    manifest = {}
    for name, files in [("train", paths), ("valid", valid)]:
        counts = []
        for path in files:
            assert str(path.relative_to(args.data)) in checked
            a = np.memmap(path, dtype=dtype, mode="r")
            counts.append((a.size, int(a.max()), int((a == 0).sum())))
        manifest[name] = dict(files=len(files), tokens=sum(c[0] for c in counts),
                              max_id=max(c[1] for c in counts), delimiters=sum(c[2] for c in counts))
    assert "tokenizer/tokenizer.json" in checked
    out = dict(checked=checked, partitions=manifest, dtype=dtype.name, tests={})
    for seq in args.seq:
        arrays, names = [], []
        for split, count in [("dev", args.dev), ("confirm", args.confirm)]:
            for name, rows in validation_rows(args.data, seq, count, split):
                arrays.append(rows)
                names.extend((split, name, i) for i in range(len(rows)))
        windows = np.ascontiguousarray(np.concatenate(arrays), dtype=dtype)
        matches = exact_matches(windows, paths, dtype, args.overlap_span)
        hashes = [hashlib.sha256(row.tobytes()).digest() for row in windows]
        dev = {h for h, name in zip(hashes, names) if name[0] == "dev"}
        duplicates = [n for n, h in zip(names, hashes) if n[0] == "confirm" and h in dev]
        out["tests"][seq] = dict(dev=args.dev, confirm=args.confirm, windows=len(windows),
                                 overlap_span=args.overlap_span or windows.shape[1],
                                 matching_train=[names[i] for i in matches], confirm_also_in_dev=duplicates)
        print(seq, "windows", len(windows), "in train", len(matches), "cross split", len(duplicates), flush=True)
    with args.out.open("x") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
