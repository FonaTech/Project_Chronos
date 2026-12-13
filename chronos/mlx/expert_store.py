"""
chronos/mlx/expert_store.py — Expert weight management for MLX (unified memory).

On Apple Silicon there is no VRAM / RAM split — all memory is unified.
"Prefetch" means loading from SSD into Python-side mx.array objects and
calling mx.eval() to materialise them in Metal shared memory.

Three logical tiers:
  Tier 0 (hot):  mx.array already eval'd (resident in Metal)
  Tier 1 (warm): evaluated arrays ready to bind to modules, including hot pages
  Tier 2 (cold): weights stored as .npy / .pt files on SSD
"""
import os
import json
import threading
import collections
import gc
from typing import Dict, List, Optional

import mlx.core as mx
import numpy as np

from chronos.io.storage import MANIFEST_FILENAME, KEY_SEP, ClusterManifest

try:
    from safetensors import safe_open as _safe_open
    _HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover
    _HAS_SAFETENSORS = False


# Expert pages cross the SSD boundary through MLX's own safetensors / npy IO:
# numpy has no bfloat16, so ``np.array(bf16)`` and safetensors' ``mlx``
# framework (which round-trips through numpy) both fail on BF16 pages.  The
# file format is unchanged (.ctsr is plain safetensors; torch-written BF16/FP16
# shards load directly).

def save_pages(path: str, tensors: Dict[str, mx.array]) -> None:
    """Atomic safetensors write in the arrays' own dtype."""
    tmp = path + ".tmp"
    mx.save_safetensors(tmp, tensors)          # appends ".safetensors"
    os.replace(tmp + ".safetensors", path)


def load_pages(path: str) -> Dict[str, mx.array]:
    return mx.load(path, format="safetensors")


def _materialize(layer_states: Dict[int, Dict[str, mx.array]]) -> None:
    """Evaluate SSD pages in the thread that loaded them.

    MLX 0.32 binds a lazy ``mx.load`` to the creating thread's stream; a page
    loaded by the prefetch thread and first evaluated by the decode thread
    raises "There is no Stream(cpu, N) in current thread".  Evaluating here
    also keeps the SSD read on the prefetch thread, off the decode path."""
    arrays = [a for params in layer_states.values() for a in params.values()]
    if arrays:
        mx.eval(*arrays)


class MLXExpertStore:
    """
    Expert weight store for MLX (unified memory — no H2D stream needed).

    Public API is intentionally similar to ExpertStore (PyTorch) so
    CacheManager can swap backends.
    """

    _PARAM_NAMES = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")

    def __init__(self, model, config, ssd_dir: str = "./expert_cache_mlx"):
        self.config = config
        self.ssd_dir = ssd_dir
        self.num_experts = config.num_experts
        os.makedirs(ssd_dir, exist_ok=True)

        from chronos.mlx.moe import ChronosMLXMOE
        self.moe_layers: List[ChronosMLXMOE] = [
            layer.mlp for layer in model.layers
            if isinstance(layer.mlp, ChronosMLXMOE)
        ]
        self.num_layers = len(self.moe_layers)

        # LRU tracking which experts are "hot" (eval'd in Metal). On Apple
        # unified memory this is a residency budget, not real VRAM.
        requested = getattr(config, "recommended_resident_experts", None)
        if requested in (None, "", 0):
            requested = getattr(config, "num_experts_per_tok", 1)
        capacity = max(1, min(self.num_experts, int(requested)))
        self._hot_lru: collections.OrderedDict = collections.OrderedDict()
        self._capacity = capacity
        # A selected expert is acquired under the same lock used to replace
        # its module. The selection callback may itself promote a cold page.
        self._lock = threading.RLock()
        self._ready = threading.Condition(self._lock)
        self._loading: set[int] = set()

        # Warm buffers: {expert_id: {layer_idx: {param_name: mx.array}}}
        self._warm: Dict[int, Dict[int, Dict[str, mx.array]]] = {}
        warm_requested = getattr(config, "recommended_ram_experts", None)
        if warm_requested in (None, "", 0):
            warm_requested = min(self.num_experts, max(capacity, capacity * 2))
        self._warm_capacity = max(capacity, min(self.num_experts, int(warm_requested)))
        # Hard budget (unified memory: hot experts also live in RAM, so the
        # RAM budget bounds both tiers).  One page = one expert, all layers.
        from chronos.config_schema import expert_budget_pages
        h = int(getattr(config, "hidden_size", 0) or 0)
        i = int(getattr(config, "moe_intermediate_size", 0) or 0)
        itemsize = int(getattr(model.embed_tokens.weight.dtype, "size", 4) or 4)
        self.page_bytes = max(1, 3 * h * i * itemsize * max(1, self.num_layers))
        self.max_resident_pages, self.ram_budget_pages = expert_budget_pages(config, self.page_bytes)
        if self.max_resident_pages is not None:
            self._capacity = min(self._capacity, self.max_resident_pages)
        if self.ram_budget_pages is not None:
            self._capacity = min(self._capacity, self.ram_budget_pages)
            self._warm_capacity = min(self._warm_capacity, self.ram_budget_pages)
        self._warm_capacity = max(self._capacity, self._warm_capacity)
        self._peak_resident_pages = 0
        self._peak_rss_bytes = 0
        self._warm_lru: collections.OrderedDict = collections.OrderedDict()
        self._cluster_manifest: ClusterManifest | None = None
        self._loaded_clusters: set[int] = set()
        self._protected_experts: set[int] = set()
        # Optional residency planner (see set_eviction_ranker); None = LRU.
        self._eviction_ranker = None
        self.storage_format = "npy"
        # Pages live in the trunk's compute dtype (one precision policy end
        # to end); a cache written in another dtype is converted once per SSD
        # read, never per forward.
        self.page_dtype = model.embed_tokens.weight.dtype
        self._stats = collections.Counter()
        self.attach_cluster_manifest(ssd_dir)

    # ── SSD serialisation ─────────────────────────────────────────

    def offload_all_to_ssd(self, clusters: Optional[List[List[int]]] = None):
        """Save all expert weights to SSD as .npy files."""
        if clusters is not None:
            if self._cluster_cache_complete():
                self._stats["cluster_cache_reused"] += 1
                return
            self._write_clustered(clusters)
            return
        if self._npy_cache_complete():
            self.storage_format = "npy"
            self._stats["npy_cache_reused"] += 1
            return
        for li, moe in enumerate(self.moe_layers):
            for ei, expert in enumerate(moe.experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    arr = getattr(expert, proj).weight
                    path = self._ssd_path(ei, li, f"{proj}.weight")
                    if not os.path.exists(path):
                        mx.save(path, arr)            # dtype-preserving (BF16 safe)

    def _cluster_cache_complete(self) -> bool:
        return self.attach_cluster_manifest(self.ssd_dir)

    def _npy_cache_complete(self) -> bool:
        for li in range(int(self.num_layers)):
            for ei in range(int(self.num_experts)):
                for pname in self._PARAM_NAMES:
                    if not os.path.exists(self._ssd_path(ei, li, pname)):
                        return False
        return True

    def _write_clustered(self, clusters: List[List[int]]):
        if not _HAS_SAFETENSORS:
            raise ImportError("MLX clustered expert cache requires safetensors.")
        os.makedirs(self.ssd_dir, exist_ok=True)
        expert_to_cluster: dict[int, int] = {}
        manifest_clusters: dict[int, tuple[str, list[int]]] = {}
        for cid, cluster in enumerate(clusters):
            tensors = {}
            for eid in cluster:
                expert_to_cluster[int(eid)] = cid
                for li, moe in enumerate(self.moe_layers):
                    expert = moe.experts[int(eid)]
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        key = f"l{li}_e{int(eid)}{KEY_SEP}{proj}.weight"
                        tensors[key] = getattr(expert, proj).weight
            file_name = f"cluster_{cid}.ctsr"
            save_pages(os.path.join(self.ssd_dir, file_name), tensors)
            manifest_clusters[cid] = (file_name, [int(e) for e in cluster])
        manifest = ClusterManifest(
            version=1,
            num_experts=self.num_experts,
            num_layers=self.num_layers,
            storage_format="safetensors",
            clusters=manifest_clusters,
            expert_to_cluster=expert_to_cluster,
        )
        with open(os.path.join(self.ssd_dir, MANIFEST_FILENAME), "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2)
        self.attach_cluster_manifest(self.ssd_dir)

    def _ssd_path(self, expert_id: int, layer_idx: int, param_name: str) -> str:
        return os.path.join(
            self.ssd_dir, f"expert_l{layer_idx}_e{expert_id}_{param_name}.npy"
        )

    def _load_from_ssd(self, expert_id: int) -> Dict[int, Dict[str, mx.array]]:
        if self._cluster_manifest is not None:
            # The loaded page is returned directly: another thread may evict it
            # from the warm tier as soon as the lock is released.
            return self._load_cluster_for_expert(expert_id) or {}

        layer_states = {}
        for li in range(self.num_layers):
            params = {}
            for name in ("gate_proj", "up_proj", "down_proj"):
                for subname in ("weight",):
                    fname = f"{name}.{subname}"
                    path = self._ssd_path(expert_id, li, fname)
                    if os.path.exists(path):
                        params[fname] = self._as_page(mx.load(path))
            if params:
                layer_states[li] = params
        _materialize(layer_states)
        if self._layer_states_complete(layer_states):
            with self._lock:
                self._stats["page_materializations"] += 1
        return layer_states

    def attach_cluster_manifest(self, manifest_dir: Optional[str] = None) -> bool:
        target = manifest_dir or self.ssd_dir
        manifest_path = os.path.join(target, MANIFEST_FILENAME)
        if not os.path.exists(manifest_path):
            return False
        if not _HAS_SAFETENSORS:
            return False
        with open(manifest_path, encoding="utf-8") as f:
            manifest = ClusterManifest.from_dict(json.load(f))
        if (
            int(getattr(manifest, "num_experts", -1)) != int(self.num_experts)
            or int(getattr(manifest, "num_layers", -1)) != int(self.num_layers)
        ):
            return False
        if set(manifest.expert_to_cluster) != set(range(int(self.num_experts))):
            return False
        for _cid, (file_name, experts) in manifest.clusters.items():
            if not os.path.exists(os.path.join(target, file_name)):
                return False
            if any(int(e) < 0 or int(e) >= int(self.num_experts) for e in experts):
                return False
        if not self._cluster_manifest_tensors_complete(manifest, target):
            return False
        self._cluster_manifest = manifest
        self.ssd_dir = target
        self.storage_format = "safetensors"
        self._loaded_clusters.clear()
        return True

    def _cluster_manifest_tensors_complete(self, manifest: ClusterManifest, target: str) -> bool:
        """Validate that every manifest expert has every layer/projection tensor.

        Old development caches only guaranteed that files existed. A stale or
        partially-written `.ctsr` then failed much later as an on-demand miss.
        Validate up front so callers can rebuild the cache before generation.
        """
        if not _HAS_SAFETENSORS:
            return False
        try:
            for _cid, (file_name, experts) in manifest.clusters.items():
                path = os.path.join(target, file_name)
                with _safe_open(path, framework="np") as f:
                    keys = set(f.keys())
                for eid in experts:
                    for li in range(int(self.num_layers)):
                        for pname in self._PARAM_NAMES:
                            key = f"l{li}_e{int(eid)}{KEY_SEP}{pname}"
                            if key not in keys:
                                self._stats["invalid_cluster_cache"] += 1
                                return False
        except Exception:
            self._stats["invalid_cluster_cache"] += 1
            return False
        return True

    def _as_page(self, arr: mx.array) -> mx.array:
        if arr.dtype != self.page_dtype:
            self._stats["page_dtype_conversions"] += 1
            return arr.astype(self.page_dtype)
        return arr

    def _parse_cluster_key(self, key: str):
        if KEY_SEP not in key:
            return None
        prefix, param_name = key.split(KEY_SEP, 1)
        if not (prefix.startswith("l") and "_e" in prefix):
            return None
        try:
            layer_str, expert_str = prefix[1:].split("_e", 1)
            return int(layer_str), int(expert_str), param_name
        except ValueError:
            return None

    def _load_cluster_for_expert(self, expert_id: int) -> Dict[int, Dict[str, mx.array]] | None:
        manifest = self._cluster_manifest
        if manifest is None or expert_id not in manifest.expert_to_cluster:
            return None
        cid = manifest.expert_to_cluster[int(expert_id)]
        with self._lock:
            if (
                cid in self._loaded_clusters
                and expert_id in self._warm
                and self._layer_states_complete(self._warm.get(expert_id))
            ):
                return self._warm[expert_id]
            resident = set(self._warm)
        file_name = manifest.cluster_file(cid)
        path = os.path.join(self.ssd_dir, file_name)
        # A cluster is an I/O unit. Unrequested neighbours may use free
        # slots but must never evict useful hot pages or displace a planned
        # prefetch. mx.load is lazy, so leave those tensors unevaluated.
        _, members = manifest.clusters[cid]
        peers = [int(e) for e in members if int(e) != expert_id and int(e) not in resident]
        free = max(0, self._warm_capacity - len(resident) - 1)
        wanted = {expert_id, *peers[:free]}
        nested: Dict[int, Dict[int, Dict[str, mx.array]]] = {}
        for key, value in load_pages(path).items():
            parsed = self._parse_cluster_key(key)
            if parsed is None:
                continue
            li, eid, pname = parsed
            if eid not in wanted:
                continue
            nested.setdefault(eid, {}).setdefault(li, {})[pname] = self._as_page(value)
        for layer_states in nested.values():
            _materialize(layer_states)
        ordered = sorted(nested.items(), key=lambda item: int(item[0]) == int(expert_id))
        with self._lock:
            self._stats["page_materializations"] += len(ordered)
            for eid, layer_states in ordered:
                if self._layer_states_complete(self._warm.get(eid)):
                    continue
                self._put_warm_locked(eid, layer_states, protected_expert_id=int(expert_id))
                self._stats["cluster_experts_loaded"] += 1
            self._stats["cluster_loads"] += 1
            self._loaded_clusters.add(cid)
            return self._warm.get(int(expert_id)) or nested.get(int(expert_id))

    # ── Prefetch (SSD → unified memory) ──────────────────────────

    def prefetch_to_ram(self, expert_ids: List[int]):
        """
        Load expert weights from SSD into evaluated mx.arrays (RAM tier).
        Call from a background thread for async prefetch.
        """
        for eid in expert_ids:
            self._fetch_to_ram(int(eid))

    def _fetch_to_ram(self, eid: int) -> Dict[int, Dict[str, mx.array]]:
        """Warm page of ``eid`` (SSD read if needed); returned even if evicted meanwhile."""
        # A sync miss can arrive while a prefetch of the same page is
        # evaluating on another stream. Condition.wait releases all nested
        # acquisitions of the RLock, including the caller's promotion lock.
        with self._ready:
            while True:
                hit = self._warm.get(eid)
                if self._layer_states_complete(hit):
                    self._touch_warm_locked(eid)
                    self._stats["warm_hits"] += 1
                    return hit
                if eid not in self._loading:
                    self._loading.add(eid)
                    break
                self._stats["coalesced_waits"] += 1
                self._ready.wait()
        try:
            layer_states = self._complete_state(self._load_from_ssd(eid))
            with self._lock:
                if not layer_states:
                    self._stats["prefetch_misses"] += 1
                    return {}
                if self._layer_states_complete(self._warm.get(eid)):
                    layer_states = self._warm[eid]
                else:
                    self._put_warm_locked(eid, layer_states, protected_expert_id=eid)
                self._stats["prefetch_loads"] += 1
            return layer_states
        finally:
            with self._ready:
                self._loading.discard(eid)
                self._ready.notify_all()

    def _touch_warm_locked(self, expert_id: int):
        if expert_id in self._warm_lru:
            self._warm_lru.move_to_end(expert_id)

    def _put_warm_locked(
        self,
        expert_id: int,
        layer_states: Dict[int, Dict[str, mx.array]],
        protected_expert_id: int | None = None,
    ):
        self._warm[expert_id] = layer_states
        self._warm_lru[expert_id] = True
        self._warm_lru.move_to_end(expert_id)
        self._evict_warm_locked(protected_expert_id=protected_expert_id)
        self._peak_resident_pages = max(self._peak_resident_pages, len(self._warm))

    def set_protected_experts(self, expert_ids: List[int] | set[int] | tuple[int, ...]):
        with self._lock:
            self._protected_experts = {
                int(eid) for eid in expert_ids
                if 0 <= int(eid) < int(self.num_experts)
            }

    def set_eviction_ranker(self, ranker=None):
        """Plug a residency planner into both tiers' eviction.

        ``ranker(candidates) -> victim`` receives the evictable pages in LRU
        order (oldest first; protected pages are already excluded) and
        returns the one to drop, e.g. ``NextUsePlanner.victim``.  ``None``
        restores plain LRU.  Eviction only decides *when* a page is read
        again: a selected page is always materialised before it runs.
        """
        with self._lock:
            self._eviction_ranker = ranker

    def _coldest_locked(self, order, skip) -> int | None:
        candidates = [c for c in order if c not in skip]
        if not candidates:
            return None
        ranker = self._eviction_ranker
        if ranker is None:
            return candidates[0]
        victim = ranker(candidates)
        return candidates[0] if victim is None else victim

    def _evict_warm_locked(self, protected_expert_id: int | None = None):
        if self._eviction_ranker is not None:
            return self._evict_warm_scored_locked(protected_expert_id)
        while len(self._warm_lru) > self._warm_capacity:
            evict_id = None
            for candidate in self._warm_lru.keys():
                if candidate == protected_expert_id or candidate in self._protected_experts:
                    continue
                if candidate not in self._hot_lru:
                    evict_id = candidate
                    break
            if evict_id is None:
                for candidate in self._warm_lru.keys():
                    if candidate != protected_expert_id and candidate not in self._protected_experts:
                        evict_id = candidate
                        break
            if evict_id is None:
                # Every other page is protected: the hard capacity still wins
                # (oldest first); only the page being inserted is kept.
                for candidate in self._warm_lru.keys():
                    if candidate != protected_expert_id:
                        evict_id = candidate
                        break
            if evict_id is None:
                return
            self._drop_warm_locked(evict_id)

    def _evict_warm_scored_locked(self, protected_expert_id: int | None = None):
        """Score-ordered warm eviction (same tiers and hard capacity as the LRU path)."""
        keep = {protected_expert_id} if protected_expert_id is not None else set()
        while len(self._warm_lru) > self._warm_capacity:
            order = list(self._warm_lru.keys())
            guarded = keep | self._protected_experts
            evict_id = self._coldest_locked(order, guarded | set(self._hot_lru.keys()))
            if evict_id is None:
                evict_id = self._coldest_locked(order, guarded)
            if evict_id is None:
                evict_id = self._coldest_locked(order, keep)
            if evict_id is None:
                return
            self._drop_warm_locked(evict_id)
            self._stats["planned_evictions"] += 1

    def _drop_warm_locked(self, eid):
        # Unified memory: a hot module aliases the warm page. Keeping it
        # executable after warm eviction would silently exceed the RAM cap.
        self._warm_lru.pop(eid, None)
        self._warm.pop(eid, None)
        if eid in self._hot_lru:
            self._hot_lru.pop(eid)
            self._stats["hot_evictions"] += 1
        self._replace_expert_with_placeholder(eid)
        self._loaded_clusters = {
            cid for cid in self._loaded_clusters if not self._cluster_evicted_locked(cid)
        }
        self._stats["warm_evictions"] += 1

    def _cluster_evicted_locked(self, cluster_id: int) -> bool:
        manifest = self._cluster_manifest
        if manifest is None:
            return False
        _file_name, experts = manifest.clusters[int(cluster_id)]
        return all(int(eid) not in self._warm for eid in experts)

    def _replace_expert_with_placeholder(self, expert_id: int):
        from chronos.mlx.moe import LazyFeedForwardMLX

        for moe in self.moe_layers:
            if 0 <= expert_id < len(moe.experts):
                moe.experts[expert_id] = LazyFeedForwardMLX()

    def _is_placeholder(self, expert) -> bool:
        from chronos.mlx.moe import LazyFeedForwardMLX

        return isinstance(expert, LazyFeedForwardMLX)

    def _layer_states_complete(self, layer_states: Dict[int, Dict[str, mx.array]] | None) -> bool:
        if not isinstance(layer_states, dict):
            return False
        for li in range(int(self.num_layers)):
            params = layer_states.get(li)
            if not isinstance(params, dict):
                return False
            if any(name not in params for name in self._PARAM_NAMES):
                return False
        return True

    def _complete_state(
        self,
        layer_states: Dict[int, Dict[str, mx.array]] | None,
    ) -> Dict[int, Dict[str, mx.array]]:
        if self._layer_states_complete(layer_states):
            return layer_states or {}
        return {}

    def _expert_live_all_layers(self, expert_id: int) -> bool:
        if int(expert_id) < 0 or int(expert_id) >= int(self.num_experts):
            return False
        for moe in self.moe_layers:
            if int(expert_id) >= len(moe.experts):
                return False
            expert = moe.experts[int(expert_id)]
            if self._is_placeholder(expert):
                return False
            try:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    getattr(expert, proj).weight
            except Exception:
                return False
        return True

    def hot_expert_ids(self) -> set[int]:
        """Return only experts that are hot and materialized in every MoE layer."""
        with self._lock:
            stale = [
                int(eid) for eid in self._hot_lru.keys()
                if not self._expert_live_all_layers(int(eid))
            ]
            for eid in stale:
                self._hot_lru.pop(eid, None)
            if stale:
                self._stats["stale_hot_drops"] += len(stale)
            return {
                int(eid) for eid in self._hot_lru.keys()
                if int(eid) < int(self.num_experts)
            }

    # ── Promote to "hot" (materialise in Metal) ───────────────────

    def promote_to_vram(self, expert_id: int) -> bool:
        """
        Materialise expert weights in Metal shared memory via mx.eval().
        On MLX there is no actual copy — just lazy evaluation.
        """
        with self._lock:
            return self._promote_locked(int(expert_id))

    def _promote_locked(self, expert_id: int) -> bool:
        if expert_id < 0 or expert_id >= int(self.num_experts):
            return False

        with self._lock:
            if expert_id in self._hot_lru:
                if self._expert_live_all_layers(expert_id):
                    self._hot_lru.move_to_end(expert_id)
                    self._stats["hot_hits"] += 1
                    return True
                self._hot_lru.pop(expert_id, None)
                self._stats["stale_hot_repairs"] += 1
            layer_states = self._warm.get(expert_id)
            if layer_states is not None:
                self._touch_warm_locked(expert_id)

        if not self._layer_states_complete(layer_states):
            layer_states = self._fetch_to_ram(expert_id)
        layer_states = self._complete_state(layer_states)
        if not layer_states:
            self._stats["promote_misses"] += 1
            return False

        # mx.eval() forces computation and pins arrays in Metal memory
        from chronos.mlx.moe import FeedForwardMLX, LazyFeedForwardMLX

        hidden = int(getattr(self.config, "hidden_size"))
        intermediate = int(getattr(self.config, "moe_intermediate_size"))
        for li in range(int(self.num_layers)):
            params = layer_states[li]
            mx.eval(*(params[name] for name in self._PARAM_NAMES))
            # Write back into the live model
            expert = self.moe_layers[li].experts[expert_id]
            if isinstance(expert, LazyFeedForwardMLX):
                # Random initialization here would consume the sampler RNG
                # once per miss and make generation depend on the page budget.
                expert = FeedForwardMLX(hidden, intermediate, page=params)
                self.moe_layers[li].experts[expert_id] = expert
                continue
            for fname in self._PARAM_NAMES:
                proj_name = fname.rsplit(".", 1)[0]
                getattr(expert, proj_name).weight = params[fname]

        if not self._expert_live_all_layers(expert_id):
            with self._lock:
                self._hot_lru.pop(expert_id, None)
                self._stats["promote_incomplete"] += 1
            return False

        with self._lock:
            if expert_id in self._hot_lru:
                self._hot_lru.move_to_end(expert_id)
            else:
                while len(self._hot_lru) >= self._capacity:
                    evicted = self._coldest_locked(
                        list(self._hot_lru.keys()), {expert_id} | self._protected_experts)
                    if evicted is None and self._eviction_ranker is not None:
                        # Every other page is protected: the hard capacity
                        # still wins, and the lowest-priority one goes.
                        evicted = self._coldest_locked(list(self._hot_lru.keys()), {expert_id})
                    if evicted is None:
                        evicted, _ = self._hot_lru.popitem(last=False)
                        if evicted == expert_id:
                            continue
                    else:
                        self._hot_lru.pop(evicted, None)
                    # Keep warm weights in unified memory, but drop the
                    # executable live module so masked MoE cannot call an
                    # expert outside the hot execution budget.
                    self._replace_expert_with_placeholder(evicted)
                    self._stats["hot_evictions"] += 1
                self._hot_lru[expert_id] = True
            self._stats["promotions"] += 1
        return True

    def replace_live_experts_with_placeholders(self):
        from chronos.mlx.moe import LazyFeedForwardMLX

        for moe in self.moe_layers:
            for ei, _expert in enumerate(moe.experts):
                moe.experts[ei] = LazyFeedForwardMLX()
        with self._lock:
            self._hot_lru.clear()
        self._stats["live_experts_dropped"] += int(self.num_experts) * int(self.num_layers)
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

    def restore_live_experts_from_saved(self):
        for eid in range(int(self.num_experts)):
            self.prefetch_to_ram([eid])
            self.promote_to_vram(eid)

    def sync_h2d(self):
        """No-op on MLX — Metal handles synchronisation internally."""
        pass

    # ── Availability mask ─────────────────────────────────────────

    def vram_availability_mask(self) -> mx.array:
        """[num_experts] float32 mask — 1.0 if expert is hot, 0.0 otherwise."""
        mask = np.zeros(self.num_experts, dtype=np.float32)
        for eid in self.hot_expert_ids():
            mask[int(eid)] = 1.0
        return mx.array(mask)

    def warm_up(self, expert_ids: Optional[List[int]] = None):
        if expert_ids is None:
            expert_ids = list(range(min(self.num_experts, self._capacity)))
        self.prefetch_to_ram(expert_ids)
        for eid in expert_ids:
            self.promote_to_vram(int(eid))

    def stats(self) -> dict:
        from chronos.io.expert_store import _process_rss_bytes
        rss = _process_rss_bytes()
        with self._lock:
            return self._stats_locked(rss)

    def _stats_locked(self, rss):
        hot_ids = self.hot_expert_ids()
        self._peak_rss_bytes = max(self._peak_rss_bytes, rss)
        return {
            "backend": "mlx",
            "rss_mb": round(rss / 2 ** 20, 1),
            "peak_rss_mb": round(self._peak_rss_bytes / 2 ** 20, 1),
            "page_bytes": self.page_bytes,
            "max_resident_pages": self.max_resident_pages,
            "ram_budget_pages": self.ram_budget_pages,
            "protected_pages": len(self._protected_experts),
            "eviction_policy": "planned" if self._eviction_ranker is not None else "lru",
            "resident_experts": len(hot_ids),
            "hot_experts": len(hot_ids),
            "hot_capacity": self._capacity,
            "warm_experts": len(self._warm),
            "warm_capacity": self._warm_capacity,
            "resident_page_bytes": len(self._warm) * self.page_bytes,
            "materialized_page_bytes": self._stats["page_materializations"] * self.page_bytes,
            "peak_resident_pages": self._peak_resident_pages,
            "storage_format": self.storage_format,
            "cluster_aware": self._cluster_manifest is not None,
            "num_clusters": len(self._cluster_manifest.clusters) if self._cluster_manifest else 0,
            "h2d_stream": "metal_unified",
            **{k: int(v) for k, v in self._stats.items()},
        }
