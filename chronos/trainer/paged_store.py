"""Crash-safe SSD paging primitives for expert training and optimizer state.

This module intentionally has no dependency on a particular accelerator.  It
provides atomic tensor pages, bounded in-memory LRU, and an async prefetch
interface that PyTorch/MPS/CUDA trainers can share.
"""
from __future__ import annotations

import collections
from contextlib import contextmanager
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch


@contextmanager
def training_evaluation(model, device):
    """Keep the same expert budget for validation, calibration and sampled text."""
    previous = model.training
    model.eval()
    try:
        with torch.no_grad():
            pager = getattr(model, "_chronos_paged_training_controller", None)
            yield pager.masks_for_forward(device) if pager is not None else None
    finally:
        model.train(previous)


class PagedTrainingController:
    """Route-aware expert residency controller for training.

    The controller deliberately keeps scheduling separate from the optimizer:
    optimizer moments are persisted by :class:`PagedOptimizerState`, while
    this object selects a bounded working set for the *next* microbatch from
    the previous batch's router probabilities.  The first batch is all
    resident (stable bootstrap); subsequent batches pass per-layer masks to
    Chronos' shared-fallback MoE path.  This gives a real bounded activation
    and expert-compute path without cloning a full ``state_dict`` on CPU.
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.enabled = bool(getattr(config, "training_paging", False))
        self.num_experts = int(getattr(config, "num_experts", 0) or 0)
        self.num_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        budget = getattr(config, "offload_working_set_experts", None)
        if budget is None:
            budget = getattr(config, "recommended_resident_experts", None)
        if budget is None:
            budget = max(1, self.num_experts // 2) if self.num_experts else 0
        hard_cap = getattr(config, "max_resident_experts", None)
        if hard_cap and int(hard_cap) > 0:
            budget = min(int(budget), int(hard_cap))
        self.active_budget = max(1, min(int(budget), self.num_experts)) if self.num_experts else 0
        self._masks = None
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        self.weight_store = None
        if self.enabled:
            page_root = os.path.join(
                str(getattr(config, "optimizer_page_dir", "./optimizer_pages")),
                "expert_weights",
            )
            page_mb = max(1, int(getattr(config, "page_size_mb", 64) or 64))
            # Store the FP32 master if present, otherwise the parameter.
            # The compute copy can always be reconstructed on a page fault.
            page_bytes = max(1, 3 * int(config.hidden_size) * int(config.moe_intermediate_size) * 4)
            os.makedirs(page_root, exist_ok=True)
            self._work = tempfile.TemporaryDirectory(prefix="weights-", dir=page_root)
            self.weight_store = TieredTensorStore(
                self._work.name, capacity=max(1, min(64, (page_mb << 20) // page_bytes)), dtype=None
            )
        # Checkpoint helpers can materialize paged weights without importing a
        # specific trainer class.
        setattr(model, "_chronos_paged_training_controller", self)
        self._step = 0
        self._cold_mass = 0.0
        self._pending_scores = {}
        self._pending_tokens = 0
        self._pending_cold = 0
        self._stats = {"paged_steps": 0, "active_experts": 0,
                       "route_tokens": 0, "cold_route_tokens": 0,
                       "fallback_weight_mass": 0.0}

    def masks_for_forward(self, device=None, *, allow_evict: bool = True):
        if not self.enabled or self.num_experts <= 0:
            return None
        if self._masks is None and getattr(self.config, "max_resident_experts", None):
            # A hard cap applies to the first forward as well as subsequent ones.
            self._masks = [torch.arange(self.num_experts) < self.active_budget for _ in range(self.num_layers)]
        if self._masks is None:
            # Bootstrap with a full mask so router probabilities are learned
            # before any expert is made cold.
            mask = torch.ones(self.num_experts, dtype=torch.bool, device=device)
            masks = [mask.clone() for _ in range(self.num_layers)]
        else:
            masks = [mask.to(device=device) if device is not None else mask
                     for mask in self._masks]
        self._apply_residency(masks, allow_evict=allow_evict)
        return masks

    @torch.no_grad()
    def _apply_residency(self, masks, *, allow_evict: bool = True):
        """Page out both compute and master storage without changing parameter identities."""
        if not self.enabled:
            return
        master_of = getattr(self.model, "_chronos_master_of", {})
        backbone = getattr(self.model, "model", self.model)
        for layer_idx, layer in enumerate(getattr(backbone, "layers", [])):
            moe = getattr(layer, "mlp", None)
            experts = getattr(moe, "experts", None)
            if experts is None or layer_idx >= len(masks):
                continue
            mask = masks[layer_idx].detach().to("cpu", dtype=torch.bool)
            for eid, expert in enumerate(experts):
                active = eid < mask.numel() and bool(mask[eid])
                # Do not evict a page whose accumulated gradient has not yet
                # been consumed by optimizer.step().  This preserves gradient
                # accumulation semantics while still shrinking residency at
                # update boundaries.
                has_pending_grad = any(p.grad is not None or master_of.get(id(p), p).grad is not None
                                       for p in expert.parameters())
                resident = active or has_pending_grad or not allow_evict
                params = dict(expert.named_parameters())
                if not params:
                    continue
                group = self._layer_group(layer_idx)
                key = PageKey(layer_idx, group, eid, "weight")
                materialized = all(param.numel() > 0 for param in params.values())
                if resident and not materialized:
                    if self.weight_store is None:
                        raise RuntimeError("training weight paging store is not initialized")
                    state = self.weight_store.get(key, device=self.device, consume=True)
                    if state is None:
                        raise RuntimeError(f"missing paged expert weight: {key.filename()}")
                    for name, param in params.items():
                        if name not in state:
                            raise RuntimeError(f"missing tensor {name} in {key.filename()}")
                        master = master_of.get(id(param))
                        if master is not None:
                            master.data = state[name].to(self.device, dtype=master.dtype)
                        param.data = state[name].to(device=self.device, dtype=param.dtype)
                elif not resident and materialized:
                    # Persist updated weights before releasing accelerator and
                    # host storage.  Empty registered Parameters keep optimizer
                    # identity stable while consuming no model-sized memory.
                    if self.weight_store is None:
                        raise RuntimeError("training weight paging store is not initialized")
                    self.weight_store.put(key, {name: master_of.get(id(p), p).data for name, p in params.items()})
                    for param in params.values():
                        master = master_of.get(id(param))
                        if master is not None:
                            master.data = torch.empty(0, device="cpu", dtype=master.dtype)
                        param.data = torch.empty(0, device="cpu", dtype=param.dtype)

    def _layer_group(self, layer_idx: int) -> int:
        prelude = int(getattr(self.config, "prelude_layers", 0) or 0)
        groups = int(getattr(self.config, "recurrent_groups", 0) or 0)
        return layer_idx - prelude if prelude <= layer_idx < prelude + groups else -1

    @torch.no_grad()
    def checkpoint_state_dict(self, *, master_state=None):
        """Fill cold placeholders on CPU without promoting masters or mutating the training set."""
        state = self.model.state_dict()
        if not self.enabled:
            return state
        backbone = getattr(self.model, "model", self.model)
        prefix = "model." if backbone is not self.model else ""
        for li, layer in enumerate(backbone.layers):
            for eid, expert in enumerate(getattr(layer.mlp, "experts", ())):
                params = dict(expert.named_parameters())
                if not any(p.numel() == 0 for p in params.values()):
                    continue
                key = PageKey(li, self._layer_group(li), eid, "weight")
                path = self.weight_store.path(key)
                page = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                for name, p in params.items():
                    if not p.numel():
                        value = page[name]
                        if not value.numel():
                            raise RuntimeError(f"empty weight {name} in {key.filename()}")
                        full_name = f"{prefix}layers.{li}.mlp.experts.{eid}.{name}"
                        state[full_name] = value.to(dtype=p.dtype)
                        if master_state is not None and id(p) in getattr(self.model, "_chronos_master_of", {}):
                            master_state[full_name] = value
        return state

    def routing_state(self):
        """At a commit the next working set can differ from the resident one."""
        if self._pending_tokens:
            raise RuntimeError("finish the pending gradient accumulation before checkpointing")
        masks = None if self._masks is None else [m.detach().cpu().clone() for m in self._masks]
        return dict(masks=masks, budget=self.active_budget, stats=dict(self._stats),
                    cold_mass=self._cold_mass, step=self._step)

    def restore_routing_state(self, state):
        masks = state["masks"]
        if self.active_budget != state["budget"] or (masks is not None and (
                len(masks) != self.num_layers or any(m.shape != (self.num_experts,) for m in masks))):
            raise ValueError("training working set differs from the checkpoint")
        self._masks = masks
        self._stats = dict(state["stats"])
        self._step, self._cold_mass = state["step"], state["cold_mass"]
        self._pending_scores.clear()
        self._pending_tokens = self._pending_cold = 0
        self.masks_for_forward(self.device)

    @torch.no_grad()
    def materialize_all(self) -> None:
        """Restore every SSD expert page for full checkpoints/evaluation."""
        if not self.enabled:
            return
        masks = [torch.ones(self.num_experts, dtype=torch.bool, device=self.device)
                 for _ in range(self.num_layers)]
        self._apply_residency(masks, allow_evict=False)

    @torch.no_grad()
    def observe(self, *, token_mask=None, commit=True):
        """Rank by total routed weight, counting each token once per executed dispatch.

        A cold token has at least one nonresident selection. Its fallback mass
        is the sum of the corresponding gate weights, in [0, 1]. The first
        all-resident observation contributes zero cold tokens and mass. Keep
        residency fixed while accumulating multiple micro-batches.
        """
        if not self.enabled or self.num_experts <= 0:
            return
        layers = []
        active_total = 0
        cold_mass = 0.0
        cold_tokens = route_tokens = 0
        for layer_idx, layer in enumerate(getattr(getattr(self.model, "model", self.model), "layers", [])):
            moe = getattr(layer, "mlp", None)
            history = getattr(moe, "iteration_router_probs", None) or []
            if not history and getattr(moe, "last_router_probs", None) is not None:
                history = [moe.last_router_probs]
            if not history:
                layers.append(torch.ones(self.num_experts, dtype=torch.bool))
                continue
            indices = getattr(moe, "iteration_topk_indices", ())
            previous = None
            if self._masks is not None and layer_idx < len(self._masks):
                previous = self._masks[layer_idx].to(history[0].device)
            scores = history[0].new_zeros(self.num_experts, dtype=torch.float32)
            misses = scores.new_zeros((), dtype=torch.long)
            keep = None if token_mask is None else token_mask.to(scores.device, torch.bool).reshape(-1)
            real = history[0].numel() // self.num_experts if keep is None else int(keep.sum().item())
            for iteration, probs in enumerate(history):
                flat = probs.float().reshape(-1, self.num_experts)
                if iteration < len(indices):
                    ids = indices[iteration].reshape(flat.shape[0], -1)
                else:
                    k = min(int(getattr(self.config, "num_experts_per_tok", 1)), self.num_experts)
                    ids = flat.topk(k, dim=-1).indices
                weights = flat.gather(1, ids)
                if getattr(moe, "norm_topk_prob", True):
                    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
                if keep is not None:
                    weights = weights * keep[:, None]
                scores.scatter_add_(0, ids.flatten(), weights.flatten())
                route_tokens += real
                if previous is not None:
                    cold = (~previous[ids]).any(-1)
                    misses += (cold if keep is None else cold & keep).sum()
            scores = self._pending_scores.get(layer_idx, 0) + scores
            if previous is not None:
                cold_tokens += int(misses.item())
            if not commit:
                self._pending_scores[layer_idx] = scores
                continue
            if previous is not None:
                cold_mass += float((scores * ~previous).sum().item())
            k = min(self.active_budget, self.num_experts)
            ids = torch.topk(scores, k=k, dim=-1).indices
            mask = torch.zeros(self.num_experts, dtype=torch.bool)
            mask[ids.cpu()] = True
            layers.append(mask)
            active_total += int(mask.sum())
        self._pending_tokens += route_tokens
        self._pending_cold += cold_tokens
        if not commit:
            return
        route_tokens, cold_tokens = self._pending_tokens, self._pending_cold
        self._pending_tokens = self._pending_cold = 0
        self._pending_scores.clear()
        if layers and route_tokens:
            self._masks = layers
            self._stats["active_experts"] = active_total
            self._stats["paged_steps"] += 1
            self._step += 1
            self._stats["route_tokens"] += route_tokens
            self._stats["cold_route_tokens"] += cold_tokens
            self._cold_mass += cold_mass
            self._stats["fallback_weight_mass"] = self._cold_mass / max(self._stats["route_tokens"], 1)
            try:
                from chronos.runtime.metrics import safe_record
                safe_record("training_active_experts", active_total)
                safe_record("training_cold_route_fraction", cold_tokens / max(route_tokens, 1))
            except Exception:
                pass

    def stats(self) -> dict:
        return {**self._stats, "enabled": self.enabled,
                "active_budget": self.active_budget,
                "weight_store": self.weight_store.summary() if self.weight_store else None}


@dataclass(frozen=True)
class PageKey:
    layer: int
    group: int
    expert: int
    kind: str = "weight"

    def filename(self) -> str:
        return f"{self.kind}_l{self.layer}_g{self.group}_e{self.expert}.pt"


class TieredTensorStore:
    """Bounded CPU page cache with atomic SSD persistence."""

    def __init__(self, root_dir: str, capacity: int = 8, *, dtype=None):
        """``dtype=None`` keeps each tensor's dtype; otherwise convert once on put."""
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)
        self.capacity = max(1, int(capacity))
        self.dtype = dtype
        self._cache: "collections.OrderedDict[PageKey, dict]" = collections.OrderedDict()
        self._lock = threading.RLock()
        self.stats = {
            "loads": 0, "stores": 0, "hits": 0, "misses": 0,
            "errors": 0, "evictions": 0,
        }

    def path(self, key: PageKey) -> str:
        return os.path.join(self.root_dir, key.filename())

    def has(self, key: PageKey) -> bool:
        with self._lock:
            return key in self._cache or os.path.exists(self.path(key))

    def put(self, key: PageKey, state: Dict[str, torch.Tensor], *, persist: bool = True) -> None:
        normalized = {
            str(name): tensor.detach().to(device="cpu", dtype=self.dtype or tensor.dtype).contiguous()
            for name, tensor in state.items()
        }
        if persist:
            self._atomic_save(key, normalized)
            self.stats["stores"] += 1
        with self._lock:
            self._cache[key] = normalized
            self._cache.move_to_end(key)
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
                self.stats["evictions"] += 1

    def get(self, key: PageKey, *, device: Optional[torch.device] = None,
            consume: bool = False) -> Optional[Dict[str, torch.Tensor]]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.stats["hits"] += 1
                state = self._cache[key]
            else:
                state = None
        if state is None:
            path = self.path(key)
            if not os.path.exists(path):
                self.stats["misses"] += 1
                return None
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
                self.stats["loads"] += 1
                with self._lock:
                    self._cache[key] = state
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.capacity:
                        self._cache.popitem(last=False)
                        self.stats["evictions"] += 1
            except Exception:
                self.stats["errors"] += 1
                return None
        if consume:
            # A hydrated training page becomes mutable. Remove the cache's
            # alias, including on CPU, before the optimizer can change it.
            with self._lock:
                if self._cache.get(key) is state:
                    self._cache.pop(key)
        if device is not None:
            return {name: value.to(device=device, non_blocking=True) for name, value in state.items()}
        return dict(state)

    def _atomic_save(self, key: PageKey, state: dict) -> None:
        target = self.path(key)
        fd, tmp = tempfile.mkstemp(prefix=".chronos-page-", suffix=".pt", dir=self.root_dir)
        os.close(fd)
        try:
            torch.save(state, tmp)
            os.replace(tmp, target)
        except Exception:
            self.stats["errors"] += 1
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def prefetch(self, keys: Iterable[PageKey], device=None) -> Dict[PageKey, Optional[dict]]:
        return {key: self.get(key, device=device) for key in keys}

    def clear_memory(self) -> None:
        with self._lock:
            self._cache.clear()

    def summary(self) -> dict:
        with self._lock:
            resident = len(self._cache)
        return {**self.stats, "resident_pages": resident, "capacity": self.capacity,
                "root_dir": self.root_dir}


class PagedOptimizerState:
    """Adam moments persisted per expert page."""

    def __init__(self, root_dir: str, capacity: int = 8):
        # Keep integer steps intact and retain FP64 for numerical reference runs.
        self.store = TieredTensorStore(root_dir, capacity=capacity, dtype=None)

    def load(self, key: PageKey, params: Dict[str, torch.Tensor], *, required=False) -> dict:
        key = PageKey(key.layer, key.group, key.expert, "adam")
        exists = self.store.has(key)
        payload = self.store.get(key, consume=True)
        if payload is None:
            if required or exists:
                raise RuntimeError(f"missing or unreadable optimizer page: {key.filename()}")
            return {
                "exp_avg": {name: torch.zeros_like(value, dtype=torch.float32) for name, value in params.items()},
                "exp_avg_sq": {name: torch.zeros_like(value, dtype=torch.float32) for name, value in params.items()},
            }
        if "meta.step" not in payload or not any(k.startswith("avg.") for k in payload):
            raise RuntimeError(f"incomplete optimizer page: {key.filename()}")
        loaded = {"exp_avg": {}, "exp_avg_sq": {}, "max_exp_avg_sq": {}, "steps": {},
                  "step": int(payload["meta.step"].item())}
        for name, p in params.items():
            if not any(prefix + name in payload for prefix in ("avg.", "sq.", "max.", "step.")):
                continue
            for field, prefix in (("exp_avg", "avg."), ("exp_avg_sq", "sq."), ("max_exp_avg_sq", "max.")):
                value = payload.get(prefix + name)
                if value is None and field == "max_exp_avg_sq":
                    continue
                if not torch.is_tensor(value) or value.shape != p.shape:
                    raise RuntimeError(f"invalid optimizer tensor {field}.{name} in {key.filename()}")
                loaded[field][name] = value
            loaded["steps"][name] = int(payload.get("step." + name, payload["meta.step"]).item())
        if not loaded["steps"]:
            raise RuntimeError(f"optimizer page schema mismatch: {key.filename()}")
        return loaded

    def save(self, key: PageKey, state: dict, *, step: int = 0) -> None:
        payload = {"meta.step": torch.tensor(int(step), dtype=torch.int64)}
        for field, prefix in (("exp_avg", "avg."), ("exp_avg_sq", "sq."), ("max_exp_avg_sq", "max.")):
            for name, value in state.get(field, {}).items():
                payload[prefix + name] = value
        for name, count in state.get("steps", {}).items():
            payload["step." + name] = torch.tensor(int(count), dtype=torch.int64)
        self.store.put(PageKey(key.layer, key.group, key.expert, "adam"), payload)
