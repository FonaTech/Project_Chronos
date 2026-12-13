"""
chronos/trainer/optim_utils.py

Shared optimizer + LR-schedule helpers used by every Chronos training stage
(pretrain, SFT, DPO, ORPO, GRPO, distill) and the WebUI Train tab.

Two reasons to centralize this:

1. Decay groups: AdamW with weight_decay applied uniformly to all params
   destabilizes LayerNorm / RMSNorm scales and hurts embeddings. Standard
   recipe is to exclude norms, biases, and embeddings from decay. Doing
   this in one place means every trainer benefits from the same correct
   recipe and we don't get drift.

2. Warmup-then-cosine schedule. The pre-0.2 schedule was pure cosine (effective
   LR at step 0 is already 0.55·base_lr), which destabilizes the first few
   hundred steps with small batches. Linear warmup over the first ~5% of
   steps then cosine decay to 10% of base is the boring-and-correct choice.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from typing import Iterable, Tuple

import torch
import torch.nn as nn

from chronos.trainer.paged_store import PageKey, PagedOptimizerState


def _decay_groups(model: nn.Module) -> Tuple[list, list]:
    """Split trainable parameters into (decay, no_decay) lists.

    No-decay: any parameter whose owning module is a LayerNorm/RMSNorm,
    any 1-D parameter (typically bias / norm scale), and any embedding
    weight (regardless of dim — embeddings are looked-up rows, not
    rotated subspaces, so decay would push *all* tokens toward zero).
    """
    decay, no_decay = [], []
    seen = set()
    for mod in model.modules():
        is_norm = isinstance(mod, nn.LayerNorm) or mod.__class__.__name__.endswith("RMSNorm")
        is_embed = isinstance(mod, nn.Embedding)
        for p in mod.parameters(recurse=False):
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if is_norm or is_embed or p.ndim < 2:
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay


def _adam_groups(decay, no_decay, names, weight_decay, lr, scale):
    groups = [{"params": decay, "weight_decay": float(weight_decay)}]
    if scale != 1.0:
        token_ids = {id(p) for p in no_decay if names[id(p)].endswith("embed_tokens.weight")}
        if token_ids:
            groups.append({"params": [p for p in no_decay if id(p) in token_ids], "weight_decay": 0.0,
                           "lr_scale": scale, "lr": lr * scale})
            no_decay = [p for p in no_decay if id(p) not in token_ids]
    groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(
    model: nn.Module,
    lr: float,
    *,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """AdamW with the standard transformer recipe applied to a Chronos model."""
    decay, no_decay = _decay_groups(model)
    scale = getattr(getattr(model, "config", None), "embedding_lr_scale", 1.0)
    names = {id(p): name for name, p in model.named_parameters()}
    return torch.optim.AdamW(
        _adam_groups(decay, no_decay, names, weight_decay, lr, scale),
        lr=float(lr), betas=betas, eps=eps,
    )


class PagedAdamW(torch.optim.AdamW):
    """AdamW with a page at a time on the accelerator and bounded CPU cache.

    Each optimizer has an isolated working directory. An explicit state_dict()
    freezes all written pages with hard links (copies if unsupported). Subsequent
    updates use atomic replacement, so older checkpoints remain resumable.
    """
    def __init__(self, named_parameters, *, page_dir: str, page_capacity: int = 8,
                 layer_to_group: dict[int, int] | None = None, embedding_lr_scale=1.0,
                 no_decay_ids=None, **kwargs):
        named = [(name, p) for name, p in named_parameters if p.requires_grad]
        self._names = {id(p): name for name, p in named}
        self._param_by_name = {name: p for name, p in named}
        self._root = os.path.abspath(page_dir)
        os.makedirs(self._root, exist_ok=True)
        self._work = tempfile.TemporaryDirectory(prefix="adam-work-", dir=self._root)
        self.page_store = PagedOptimizerState(self._work.name, capacity=page_capacity)
        self._written = set()
        self._snapshot = None
        self.peak_live_expert_state_bytes = 0
        self._layer_to_group = {int(k): int(v) for k, v in (layer_to_group or {}).items()}
        # Keep the canonical two-group decay policy when callers provide a
        # model's named parameters.  Explicit ``params`` remains supported for
        # direct PyTorch use.
        if "params" not in kwargs:
            decay, no_decay = [], []
            for name, p in named:
                skip = id(p) in no_decay_ids if no_decay_ids is not None else (
                    p.ndim < 2 or name.endswith(("embed_tokens.weight", "norm.weight", ".bias")))
                if skip:
                    no_decay.append(p)
                else:
                    decay.append(p)
            groups = _adam_groups(decay, no_decay, self._names, kwargs.pop("weight_decay", 0.01),
                                  kwargs.get("lr", 0.001), embedding_lr_scale)
            super().__init__(groups, **kwargs)
        else:
            super().__init__([p for _, p in named], **kwargs)

    def _page_key(self, name: str):
        parts = name.split(".")
        try:
            li = int(parts[2]) if parts[:2] == ["model", "layers"] else None
            if li is None:
                return None
            expert_at = parts.index("experts")
            eid = int(parts[expert_at + 1])
        except (ValueError, IndexError):
            return None
        group = self._layer_to_group.get(li, li)
        return PageKey(li, group, eid, "adam")

    def _partition(self):
        """Group by real parameter identity, also after a master-weight swap."""
        pages = {}
        for index, group in enumerate(self.param_groups):
            for param in group["params"]:
                name = self._names.get(id(param), "")
                key = self._page_key(name)
                suffix = name.split(f"experts.{key.expert}.", 1)[-1] if key else name
                pages.setdefault(key, []).append((index, suffix, param))
        return pages

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        groups = self.param_groups
        try:
            for key, members in self._partition().items():
                if not any(p.grad is not None for _, _, p in members):
                    continue
                # AdamW keeps a per-tensor step, so disjoint groups can use the
                # native kernel independently. No implicit zero gradients.
                selected = [dict(group, params=[]) for group in groups]
                for i, _, p in members:
                    selected[i]["params"].append(p)
                self.param_groups = selected
                if key is not None and key in self._written:
                    self._hydrate(key, members)
                super().step()
                if key is not None:
                    self._persist(key, members)
        finally:
            self.param_groups = groups
        return loss

    def _hydrate(self, key, members):
        params = {suffix: p for _, suffix, p in members}
        saved = self.page_store.load(key, params, required=True)
        for i, suffix, p in members:
            if suffix not in saved["exp_avg"]:
                continue  # this tensor has never received a gradient
            group = self.param_groups[i]
            device = p.device if group.get("capturable") or group.get("fused") else "cpu"
            state = self.state[p]
            state["step"] = torch.tensor(float(saved["steps"][suffix]), device=device)
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if field == "max_exp_avg_sq" and not group.get("amsgrad"):
                    continue
                state[field] = saved[field][suffix].to(device=p.device, dtype=p.dtype)

    def _persist(self, key, members):
        page = {"exp_avg": {}, "exp_avg_sq": {}, "max_exp_avg_sq": {}, "steps": {}}
        size = 0
        for _, suffix, p in members:
            state = self.state.get(p)
            if not state:
                continue
            page["steps"][suffix] = int(state["step"])
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if field in state:
                    value = state[field]
                    page[field][suffix] = value
                    size += value.numel() * value.element_size()
        if not page["steps"]:
            return
        self.peak_live_expert_state_bytes = max(self.peak_live_expert_state_bytes, size)
        self.page_store.save(key, page, step=max(page["steps"].values()))
        self._written.add(key)
        self._snapshot = None
        for _, _, p in members:
            self.state.pop(p, None)

    @staticmethod
    def _link(source, destination):
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)

    def state_dict(self):
        payload = super().state_dict()
        if self._snapshot is None and self._written:
            directory = tempfile.mkdtemp(prefix="adam-snapshot-", dir=self._root)
            for key in self._written:
                self._link(self.page_store.store.path(key), os.path.join(directory, key.filename()))
            self._snapshot = os.path.basename(directory)
        payload["chronos_paging"] = {
            "page_dir": self._root, "snapshot": self._snapshot,
            "stats": self.page_store.store.summary(),
            "expert_pages": sorted(key.filename() for key in self._written),
        }
        return payload

    @torch.no_grad()
    def evict_expert_moments(self) -> None:
        """Also support importing a full conventional AdamW state."""
        if not any(self._page_key(self._names.get(id(p), "")) for p in self.state):
            return
        for key, members in self._partition().items():
            if key is not None:
                self._persist(key, members)

    def load_state_dict(self, state_dict):
        payload = dict(state_dict)
        envelope = payload.pop("chronos_paging", {})
        keys = {key.filename(): key for key in self._partition() if key is not None}
        snap = envelope.get("snapshot")
        if snap is not None and (not snap.startswith("adam-snapshot-") or os.path.basename(snap) != snap):
            raise ValueError("Invalid optimizer snapshot directory")
        # Deliberately use the configured root. A relocated checkpoint must
        # carry its snapshot subdirectory, never a path picked by the payload.
        source = os.path.join(self._root, snap) if snap else self._root
        names = set(envelope.get("expert_pages", []))
        if envelope and "snapshot" not in envelope:
            # Legacy manifests only listed the last entries of the CPU LRU.
            names.update(n for n in keys if os.path.isfile(os.path.join(source, n)))
        if not names.issubset(keys):
            raise ValueError("Unexpected expert page in optimizer checkpoint")
        work = tempfile.TemporaryDirectory(prefix="adam-work-", dir=self._root)
        for name in names:
            self._link(os.path.join(source, name), os.path.join(work.name, name))
        result = super().load_state_dict(payload)
        self.page_store = PagedOptimizerState(work.name, capacity=self.page_store.store.capacity)
        self._work = work
        self._written = {keys[n] for n in names}
        self._snapshot = snap
        self.evict_expert_moments()
        return result


def build_paged_optimizer(model: nn.Module, lr: float, *, page_dir: str,
                          weight_decay: float = 0.01, betas=(0.9, 0.95), eps=1e-8):
    cfg = getattr(model, "config", None)
    if cfg is None and hasattr(model, "model"):
        cfg = getattr(model.model, "config", None)
    prelude = int(getattr(cfg, "prelude_layers", 0) or 0)
    groups = int(getattr(cfg, "recurrent_groups", 0) or 0)
    layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    layer_to_group = {
        li: (li - prelude if groups and prelude <= li < prelude + groups else -1)
        for li in range(layers)
    }
    # ``page_size_mb`` is a memory budget, not merely an informational field:
    # derive a bounded in-RAM page cache from the largest expert tensor set.
    page_mb = max(1, int(getattr(cfg, "page_size_mb", 64) or 64))
    expert_sizes = {}
    for name, param in model.named_parameters():
        if ".experts." in name:
            try:
                layer, suffix = name.split(".experts.", 1)
                eid = (layer, int(suffix.split(".", 1)[0]))
            except (IndexError, ValueError):
                eid = -1
            expert_sizes[eid] = expert_sizes.get(eid, 0) + 2 * param.numel() * max(4, param.element_size())
    expert_bytes = max(expert_sizes.values(), default=1)
    page_capacity = max(1, int((page_mb * 1024 * 1024) / expert_bytes))
    # Keep a modest upper bound so an over-large page_size does not defeat
    # the purpose of bounded paging on machines with ample RAM.
    page_capacity = min(page_capacity, 256)
    return PagedAdamW(
        model.named_parameters(), page_dir=page_dir,
        page_capacity=page_capacity,
        layer_to_group=layer_to_group,
        no_decay_ids={id(p) for p in _decay_groups(model)[1]},
        embedding_lr_scale=getattr(cfg, "embedding_lr_scale", 1.0),
        lr=float(lr), weight_decay=float(weight_decay), betas=betas, eps=eps,
    )


def build_configured_optimizer(
    model: nn.Module,
    config,
    *,
    lr: float,
    weight_decay: float = 0.01,
    betas=(0.9, 0.95),
    eps=1e-8,
):
    """Build the optimizer selected by the v2 training configuration.

    ``optimizer_paging`` is the explicit switch for SSD-persisted Adam
    moments.  ``training_paging`` also enables it because a paged training
    run without paged optimizer state would immediately recreate a full
    accelerator/CPU moment footprint at the first step.  Keeping this policy
    in one function prevents the six stage trainers and the WebUI from
    silently diverging.
    """
    paged = bool(
        getattr(config, "optimizer_paging", False)
        or getattr(config, "training_paging", False)
    )
    if paged:
        return build_paged_optimizer(
            model,
            lr=lr,
            page_dir=str(getattr(config, "optimizer_page_dir", "./optimizer_pages")),
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )
    return build_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
    )


def get_lr(
    current_step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_steps: int | None = None,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup → cosine decay to `min_lr_ratio · base_lr`.

    `current_step` is 1-indexed (matches every trainer's `enumerate(loader, start=1)`).
    Falls back to a constant `base_lr` when `total_steps <= 0`.
    """
    if total_steps is None or total_steps <= 0:
        return float(base_lr)
    if warmup_steps is None:
        warmup_steps = max(1, min(500, total_steps // 20))
    step = max(1, int(current_step))
    if step <= warmup_steps:
        return float(base_lr) * (step / float(warmup_steps))
    progress = (step - warmup_steps) / max(1, (total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (min_lr_ratio + (1.0 - min_lr_ratio) * cos)


def apply_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set the learning rate on every param-group in `optimizer`."""
    for g in optimizer.param_groups:
        g["lr"] = float(lr) * g.get("lr_scale", 1.0)
