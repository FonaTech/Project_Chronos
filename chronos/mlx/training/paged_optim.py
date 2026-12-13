"""Exact AdamW on SSD-backed expert states for MLX.

The forward pass and gradients remain dense. Only the routed experts' FP32
masters and moments move to SSD. Each updated compute tensor is evaluated
before the state page is released. Historical generations stay immutable
until the stage trainer's rollback window has passed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

from chronos.mlx.training.optim import MixedPrecisionAdamW


class PagedMixedPrecisionAdamW(MixedPrecisionAdamW):
    """Use one Adam step across pages. The cap is on state payload per page.

    The file header, compute weights, gradients, prior state and transient
    arithmetic buffers are separate from this cap.
    """

    def __init__(self, learning_rate, *, page_dir, page_size_mb=64, **kwargs):
        super().__init__(learning_rate, **kwargs)
        self.directory = Path(page_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit = max(1, int(page_size_mb)) << 20
        self._versions = {}
        self._next = 1
        self._pages = []
        self._tiles = {}
        self._skip = set()
        self._pending = {}
        self.state["page_generation"] = mx.array(0, mx.uint32)
        self.stats = {"read_bytes": 0, "written_bytes": 0, "page_count": 0, "max_page_payload": 0}
        self.paged_finite = True

    def init(self, parameters):
        # Layout is independent of dict insertion order and Python object ids.
        plan, chunk, used = [], [], 0
        signature = []
        self.stats["max_page_payload"] = 0
        self._tiles.clear()
        for path, p in sorted(tree_flatten(parameters)):
            if ".mlp.experts." not in path:
                continue
            stride = 12 if p.dtype in (mx.float16, mx.bfloat16) else 8
            capacity = self.limit // stride
            # Preserve the original path, rank and layout hash for matrices
            # that fit. Larger projections may straddle several pages.
            if p.size > capacity:
                self._tiles[path] = [(f"{path}#{i}", i, min(i + capacity, p.size))
                                     for i in range(0, p.size, capacity)]
            for key, start, stop in self._tiles.get(path, [(path, 0, p.size)]):
                size = (stop - start) * stride
                if used and used + size > self.limit:
                    plan.append(tuple(chunk))
                    used, chunk = 0, []
                chunk.append(key)
                used += size
                self.stats["max_page_payload"] = max(self.stats["max_page_payload"], used)
            signature.append((path, tuple(p.shape), str(p.dtype)))
            self._skip.add(id(p))
        if chunk:
            plan.append(tuple(chunk))
        self._pages = plan
        self.stats["page_count"] = len(plan)
        self.layout = hashlib.sha256(repr((plan, signature)).encode()).hexdigest()
        try:
            super().init(parameters)
        finally:
            self._skip.clear()

        def mark(path, parameter, state):
            if ".mlp.experts." in path:
                state["paged_name"] = path
        tree_map_with_path(mark, parameters, self.state)

    def init_single(self, parameter, state):
        if id(parameter) not in self._skip:
            super().init_single(parameter, state)

    def apply_single(self, gradient, parameter, state):
        if "paged_name" not in state:
            return super().apply_single(gradient, parameter, state)
        name = state["paged_name"]
        if name in self._tiles:
            g, p = gradient.reshape(-1), parameter.reshape(-1)
            for key, start, stop in self._tiles[name]:
                self._pending[key] = (g[start:stop], p[start:stop], state["decay"])
        else:
            self._pending[name] = (gradient, parameter, state["decay"])
        return parameter

    def _update_page(self, paths, src, dst):
        previous = {} if src is None else mx.load(str(src), format="safetensors")
        updated, payload = {}, {}
        for name in paths:
            grad, param, decay = self._pending.pop(name)
            local = {"decay": decay}
            if src is None:
                super().init_single(param, local)
            else:
                keys = ("m", "v", "master") if param.dtype in (mx.float16, mx.bfloat16) else ("m", "v")
                for key in keys:
                    value = previous[f"{name}.{key}"]
                    if value.shape != param.shape or value.dtype != mx.float32:
                        raise ValueError(f"invalid Adam state for {name}.{key}")
                    local[key] = value
            updated[name] = super().apply_single(grad, param, local)
            payload.update({f"{name}.{k}": v for k, v in local.items() if isinstance(v, mx.array)})
        finite = mx.all(mx.stack([mx.isfinite(x).all() for x in payload.values()]))
        mx.eval(updated, payload, finite)
        self.paged_finite &= bool(finite.item())
        mx.save_safetensors(str(dst), payload)
        if src is not None:
            self.stats["read_bytes"] += src.stat().st_size
        self.stats["written_bytes"] += dst.stat().st_size
        return updated

    def _publish(self, temp, source):
        generation = self._next
        self._next += 1
        self._versions[generation] = (temp, source)
        self.state["page_generation"] = mx.array(generation, mx.uint32)
        # The stage trainer can roll back to either of the last two versions.
        keep = {generation, source, self._versions[source][1] if source else 0}
        for old in set(self._versions) - keep:
            self._versions.pop(old)[0].cleanup()

    def _page_paths(self, version):
        if not version:
            return []
        directory = Path(self._versions[version][0].name)
        return [directory / f"{i}.safetensors" for i in range(len(self._pages))]

    def apply_gradients(self, gradients, parameters):
        if not self._initialized:
            self.init(parameters.trainable_parameters() if hasattr(parameters, "trainable_parameters") else parameters)
        if not self._pages:
            return super().apply_gradients(gradients, parameters)
        source = int(self.state["page_generation"].item())
        before = tree_map(lambda x: x, self.state)
        temp = tempfile.TemporaryDirectory(dir=self.directory, prefix="chronos-adam-")
        self.paged_finite = True
        try:
            # MLX increments the step once. Only the non-expert states are
            # kept in this tree. Expert updates use that same bias correction.
            output = super().apply_gradients(gradients, parameters)
            if self._pending.keys() != {name for page in self._pages for name in page}:
                raise ValueError("paged AdamW requires gradients for every trainable expert tensor")
            files = self._page_paths(source)
            weights = {}
            for index, page in enumerate(self._pages):
                path = Path(temp.name) / f"{index}.safetensors"
                weights.update(self._update_page(page, files[index] if source else None, path))
            def reassemble(name, p):
                if name in self._tiles:
                    parts = [weights.pop(key) for key, _, _ in self._tiles[name]]
                    matrix = mx.concatenate(parts).reshape(p.shape)
                    mx.eval(matrix)
                    return matrix
                return weights.get(name, p)

            result = tree_map_with_path(reassemble, output)
            self._publish(temp, source)
            return result
        except BaseException:
            self.state = before
            temp.cleanup()
            raise
        finally:
            self._pending.clear()

    def snapshot_info(self):
        return {"layout": self.layout, "pages": len(self._page_paths(int(self.state["page_generation"].item())))}

    def write_pages(self, stream):
        """Append length-delimited state files to the atomic LongRun checkpoint."""
        for path in self._page_paths(int(self.state["page_generation"].item())):
            stream.write(struct.pack(">Q", path.stat().st_size))
            checksum = hashlib.sha256()
            with path.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    checksum.update(block)
                    stream.write(block)
            stream.write(checksum.digest())

    def restore_pages(self, stream, info):
        if info["layout"] != self.layout or info["pages"] not in (0, len(self._pages)):
            raise ValueError("paged optimizer layout differs from the checkpoint")
        if info["pages"] == 0:
            if int(self.step.item()) and self._pages:
                raise ValueError("optimizer checkpoint has no expert pages")
            self.state["page_generation"] = mx.array(0, mx.uint32)
            return
        temp = tempfile.TemporaryDirectory(dir=self.directory, prefix="chronos-adam-")
        try:
            for i in range(info["pages"]):
                raw = stream.read(8)
                if len(raw) != 8:
                    raise ValueError("truncated optimizer page header")
                remaining, = struct.unpack(">Q", raw)
                checksum = hashlib.sha256()
                with (Path(temp.name) / f"{i}.safetensors").open("wb") as fh:
                    while remaining:
                        block = stream.read(min(remaining, 1 << 20))
                        if not block:
                            raise ValueError("truncated optimizer page")
                        checksum.update(block)
                        fh.write(block)
                        remaining -= len(block)
                if checksum.digest() != stream.read(32):
                    raise ValueError(f"optimizer page {i} checksum mismatch")
            self._publish(temp, 0)
            self.paged_finite = True
        except BaseException:
            temp.cleanup()
            raise
