"""Time-budgeted, resumable MLX training runs (pretrain → SFT → evaluation).

Designed for multi-day benchmark runs on Apple silicon:

* The wall-clock budget is split across phases; after a short throughput
  probe every phase's optimizer-step count is derived from the *measured*
  tokens/s, so the LR schedule (warmup + cosine) ends when the budget does.
* Every ``checkpoint_every_s`` the full state (BF16 weights, FP32 masters and
  moments, data-stream RNG, phase/step) is written atomically; ``resume``
  continues bit-for-bit from the last snapshot.
* Metrics go to ``metrics.jsonl`` (one JSON object per log interval) —
  losses by component, recurrent depth/halting, routing balance/entropy,
  lookahead recall, grad norm, LR, tokens/s, memory, plus periodic
  validation CE.  The UI monitor tails this file.

The runner is task-agnostic.  A task adds its own quality metrics by
subclassing ``LongRun`` and overriding ``task_eval`` (called at every
validation and once at the end); whatever keys it returns are logged next to
``valid_ce`` and discovered by the monitor.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
from dataclasses import asdict, dataclass, field

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten


@dataclass
class PhaseSpec:
    name: str                       # "pretrain" | "sft"
    budget_fraction: float
    peak_lr: float
    tokens_per_step: int            # optimizer-step token budget (micro × accum)
    micro_tokens: int = 8192        # tokens per forward/backward
    seq_len: int = 512              # pretrain window
    warmup_fraction: float = 0.02
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    # Length curriculum: ``[[progress, seq_len], ...]`` (progress = elapsed fraction
    # of the phase, ascending).  The window length steps up as the phase advances;
    # micro_tokens stays fixed, so rows shrink as rows get longer.  None = seq_len.
    seq_len_curriculum: list | None = None
    # SFT: join short records into full rows (``seq_len`` tokens) with separators.
    pack_sft: bool = False
    # An explicit count fixes the step scheduler from update one. Without
    # it the original time-budgeted throughput estimate remains available.
    steps: int | None = None


@dataclass
class RunSpec:
    run_dir: str
    shards_dir: str
    tokenizer_dir: str
    model_config: dict
    phases: list[PhaseSpec]
    budget_hours: float = 72.0
    eval_reserve_fraction: float = 0.04
    log_every_steps: int = 20
    validate_every_s: float = 3600.0
    checkpoint_every_s: float = 1800.0
    # Task-metric sample counts handed to ``LongRun.task_eval`` (0 = skip):
    # at each validation and once at the end of the run.
    eval_samples: int = 0
    final_eval_samples: int = 0
    seed: int = 1234
    dtype: str = "bfloat16"
    # "time": warmup + cosine over the phase's wall-clock budget, so the LR
    # reaches its floor exactly at the deadline even if throughput varies
    # (shared GPU, thermal throttling).  "step": classic step schedule.
    schedule: str = "time"
    # Telemetry (monitor pages): per-tensor weight/grad/update statistics every
    # ``tensor_stats_every_s`` (0 = off) and per-virtual-layer routing.
    tensor_stats_every_s: float = 1800.0
    # Start from these weights instead of a fresh initialization (a bundle's
    # ``model/*.pth``).  The checkpoint's topology and vocabulary must match
    # ``model_config``; optimizer state starts fresh.  Ignored on resume.
    init_checkpoint: str | None = None
    # Exported checkpoints are ``<run_dir>/<export_prefix>_<phase>[.best].pth``.
    export_prefix: str = "chronos"
    extra: dict = field(default_factory=dict)


def lr_at(step: int, total: int, peak: float, warmup_fraction: float, min_ratio: float) -> float:
    warmup = max(1, int(total * warmup_fraction))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def lr_at_fraction(progress: float, peak: float, warmup_fraction: float, min_ratio: float,
                   first_steps: int) -> float:
    """Warmup + cosine as a function of elapsed budget fraction in [0, 1]."""
    progress = min(1.0, max(0.0, progress))
    wf = max(1e-6, warmup_fraction)
    if progress < wf:
        return peak * max(progress / wf, 1e-3 * min(first_steps + 1, 10))
    t = (progress - wf) / max(1e-6, 1 - wf)
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def _atomic_write(path: str, write) -> None:
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def _snapshot_arrays(tree) -> dict:
    # The write is synchronous and MLX arrays are immutable. NumPy can
    # export a buffer view instead of duplicating every live array on the
    # unified-memory device. Keep the original BF16-as-FP32 disk format.
    return {k: np.asarray(v.astype(mx.float32)) if v.dtype == mx.bfloat16 else np.asarray(v)
            for k, v in tree_flatten(tree)}


def _snapshot_dtypes(tree) -> dict:
    return {k: str(v.dtype) for k, v in tree_flatten(tree)}


def _restore_arrays(flat: dict, dtypes: dict):
    items = []
    for k, v in flat.items():
        arr = mx.array(v)
        if dtypes.get(k) == "mlx.core.bfloat16":
            arr = arr.astype(mx.bfloat16)
        items.append((k, arr))
    return tree_unflatten(items)


def _optimizer_snapshot(optimizer) -> dict:
    flat = {k: v for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)}
    snap = {"arrays": {k: np.asarray(v) for k, v in flat.items()},
            "dtypes": {k: str(v.dtype) for k, v in flat.items()}}
    if hasattr(optimizer, "snapshot_info"):
        snap["expert_pages"] = optimizer.snapshot_info()
    return snap


def _verify_arrays(kind, expected, saved, dtypes):
    """Reject partial restores before replacing any live tensors."""
    expected = {k: v for k, v in tree_flatten(expected) if isinstance(v, mx.array)}
    mismatch = expected.keys() ^ saved.keys()
    if mismatch:
        raise ValueError(f"{kind} checkpoint keys differ: {sorted(mismatch)[:3]}")
    for k, v in expected.items():
        storage = "float32" if v.dtype == mx.bfloat16 else str(v.dtype).rsplit(".", 1)[-1]
        if (saved[k].shape != v.shape or dtypes.get(k, str(v.dtype)) != str(v.dtype)
                or saved[k].dtype != np.dtype(storage)):
            raise ValueError(f"{kind} checkpoint shape or dtype differs for {k}")


def _resume_settings(config):
    """A weight's meaning can change even if its name and shape do not."""
    keys = ("embedding_scale", "embedding_lr_scale", "num_attention_heads", "num_key_value_heads",
            "rope_theta", "rope_layout", "rope_dim", "sliding_window_size", "num_experts_per_tok",
            "router_scope", "norm_topk_prob", "recurrent_enabled", "recurrent_order",
            "recurrent_attention_mode", "recurrent_later_groups", "recurrent_later_topk",
            "recurrent_dt_param", "recurrent_dt_min", "recurrent_dt_max", "adaptive_halting",
            "recurrent_accumulation", "min_recurrent_depth", "prelude_layers", "coda_layers")
    return {k: getattr(config, k, None) for k in keys}


def _optimizer_restore(optimizer, model, snap: dict, stream=None) -> None:
    if ("expert_pages" in snap) != hasattr(optimizer, "restore_pages"):
        raise ValueError("optimizer_paging must match the checkpoint when resuming")
    optimizer.init(model.trainable_parameters())       # recreates python-side decay flags
    _verify_arrays("optimizer", optimizer.state, snap["arrays"], snap.get("dtypes", {}))
    current = dict(tree_flatten(optimizer.state))
    for k, v in snap["arrays"].items():
        current[k] = mx.array(v)
    optimizer.state = tree_unflatten(list(current.items()))
    if "expert_pages" in snap:
        optimizer.restore_pages(stream, snap["expert_pages"])


def token_mask_for(labels) -> np.ndarray | None:
    """Real-token mask ``[B, S]`` of a batch whose labels are aligned with the
    inputs (``PretrainSource``/``SFTSource`` pairs, ``labels[t]`` = token t+1).
    A row's real tokens end one past its last supervised label (that input
    holds the record's final token); later positions are right-padding.
    Prompt tokens stay real.  ``None`` when nothing is padded (packed
    pretraining), so packed batches keep the exact unmasked loss.  Same rule
    as ``trainer.real_token_mask(labels, aligned=True)``."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.size == 0 or not (labels[:, -1] == -100).any():
        return None
    pos = np.arange(labels.shape[1])
    last = np.where(labels != -100, pos[None, :], -1).max(axis=1)
    mask = (last[:, None] >= 0) & (pos[None, :] <= (last + 1)[:, None])
    return None if mask.all() else mask


class RoutingCounts:
    """Top-k dispatch counts, router probability mass and entropy per virtual
    layer, summed over every micro-batch of a step (real tokens only).

    Training telemetry used to read the last micro-batch alone, padding
    included; a step's full batch is what the router losses see."""

    def __init__(self):
        self.load = self.importance = self.entropy = None
        self.tokens = 0

    def add(self, router: mx.array | None, top_k: int, token_mask=None, *, model=None) -> None:
        if router is None:
            return
        E, V = router.shape[-1], router.shape[2]
        flat = router.reshape(-1, V, E).astype(mx.float32)                      # [N, V, E]
        w = mx.ones((flat.shape[0],)) if token_mask is None else \
            mx.array(np.asarray(token_mask).reshape(-1), dtype=mx.float32)
        from chronos.mlx.training.trainer import _dispatch_mask
        hits = _dispatch_mask(model, router)
        if hits is None:
            top = mx.argpartition(-flat, kth=top_k - 1, axis=-1)[..., :top_k]
            hits = (top[..., None] == mx.arange(E)).any(-2)
        hits = hits.reshape(-1, V, E).astype(mx.float32)
        ent = -(flat * mx.log(mx.maximum(flat, 1e-9))).sum(-1)                  # [N, V]
        load, imp = (hits * w[:, None, None]).sum(0), (flat * w[:, None, None]).sum(0)
        ent = (ent * w[:, None]).sum(0)
        n = w.sum()
        mx.eval(load, imp, ent, n)
        if self.load is None:
            self.load, self.importance, self.entropy = load, imp, ent
        else:
            self.load, self.importance, self.entropy = self.load + load, self.importance + imp, self.entropy + ent
        self.tokens += int(n.item())

    def summary(self, top_k: int) -> dict:
        if self.load is None or self.tokens <= 0:
            return {}
        E = self.load.shape[-1]
        load = self.load / mx.maximum(self.load.sum(-1, keepdims=True), 1)        # [V, E] dispatch share
        cv = load.std(-1) / mx.maximum(load.mean(-1), 1e-9)                      # [V]
        entropy = (self.entropy / self.tokens).mean()
        dead = (load.max(0) < (0.05 / E)).sum()
        mx.eval(load, cv, entropy, dead)
        return {"route_entropy": float(entropy.item()), "route_entropy_max": float(math.log(E)),
                "load_cv": float(cv.mean().item()), "load_cv_max": float(cv.max().item()),
                "dead_experts": int(dead.item()),
                "max_expert_load": float(load.max().item() * E), "min_expert_load": float(load.min().item() * E),
                "route_tokens": int(self.tokens)}


def routing_metrics(router: mx.array | None, top_k: int, token_mask=None) -> dict:
    """Load balance and confidence over every real-token dispatch ``[B, S, V, E]``
    (``token_mask`` ``[B, S]``, 1 = real; ``None`` = all positions)."""
    acc = RoutingCounts()
    acc.add(router, top_k, token_mask)
    return acc.summary(top_k)


def recurrent_metrics(state: dict | None) -> dict:
    if not state:
        return {}
    out = {}
    for key in ("ponder_loss", "distill_loss", "stability_loss", "contraction", "early_exit_ratio"):
        if key in state:
            out["rec_" + key] = float(mx.array(state[key]).item())
    if "depth_used" in state:
        d = state["depth_used"].astype(mx.float32)
        out["rec_depth_mean"] = float(d.mean().item())
        out["rec_depth_per_group"] = [round(float(v), 3) for v in np.array(d.mean(axis=(0, 1))).tolist()]
    if "halting_probs" in state:
        h = state["halting_probs"].astype(mx.float32)          # [B, S, G, D] accumulated mass
        out["rec_halt_mass_by_step"] = [round(float(v), 3) for v in np.array(h.mean(axis=(0, 1, 2))).tolist()]
    return out


def curriculum_seq_len(phase, progress: float) -> int:
    """Window length for ``progress`` in [0, 1] under ``phase.seq_len_curriculum``."""
    stages = getattr(phase, "seq_len_curriculum", None)
    if not stages:
        return int(phase.seq_len)
    length = int(stages[0][1])
    for start, n in stages:
        if progress >= float(start):
            length = int(n)
    return length


class PretrainSource:
    def set_seq_len(self, n: int) -> None:
        self.stream.seq_len = int(n)
        self.valid.seq_len = int(n)

    def __init__(self, shards_dir, seq_len, seed):
        from chronos.data.shards import PackedTokenStream, manifest_dtype
        dtype = manifest_dtype(shards_dir)
        self.stream = PackedTokenStream(os.path.join(shards_dir, "pretrain", "train"), seq_len, dtype=dtype, seed=seed)
        self.valid = PackedTokenStream(os.path.join(shards_dir, "pretrain", "valid"), seq_len, dtype=dtype, seed=seed + 1)

    def batch(self, micro_tokens: int):
        length = min(micro_tokens, self.stream.seq_len)
        rows = micro_tokens // length
        arr = self.stream.batch(rows, seq_len=length)
        return arr[:, :-1], arr[:, 1:]                         # inputs, next-token labels

    def valid_batches(self, n: int, micro_tokens: int):
        rng_state = self.valid.rng.bit_generator.state
        self.valid.rng = np.random.default_rng(0)               # fixed validation windows
        length = min(micro_tokens, self.valid.seq_len)
        rows = micro_tokens // length
        out = [self.valid.batch(rows, seq_len=length) for _ in range(n)]
        self.valid.rng.bit_generator.state = rng_state
        return [(a[:, :-1], a[:, 1:]) for a in out]

    def rng_state(self):
        return self.stream.rng.bit_generator.state

    def set_rng_state(self, state):
        self.stream.rng.bit_generator.state = state


class SFTSource:
    pack_len = 0  # Sources that supply their own records may omit packed drawing.

    def __init__(self, shards_dir, seed, pack_len: int = 0):
        self.pack_len = int(pack_len or 0)
        from chronos.data.shards import SFTRecords, manifest_dtype
        dtype = manifest_dtype(shards_dir)
        self.records = SFTRecords(os.path.join(shards_dir, "sft", "train"), dtype=dtype, seed=seed)
        self.valid = SFTRecords(os.path.join(shards_dir, "sft", "valid"), dtype=dtype, seed=seed + 1)

    @staticmethod
    def _shift(ids, labels):
        return ids[:, :-1], labels[:, 1:]                      # labels already -100 outside replies

    def batch(self, micro_tokens: int):
        if self.pack_len:
            return self._shift(*self.records.packed_batch(micro_tokens, min(micro_tokens, self.pack_len)))
        return self._shift(*self.records.batch(micro_tokens))

    def valid_batches(self, n: int, micro_tokens: int):
        state = self.valid.rng.bit_generator.state
        self.valid.rng = np.random.default_rng(0)
        draw = (lambda: self.valid.packed_batch(micro_tokens, self.pack_len)) if self.pack_len else \
            (lambda: self.valid.batch(micro_tokens))
        out = [self._shift(*draw()) for _ in range(n)]
        self.valid.rng.bit_generator.state = state
        return out

    def rng_state(self):
        return self.records.rng.bit_generator.state

    def set_rng_state(self, state):
        self.records.rng.bit_generator.state = state


def micro_budgets(step: int, micro: int, row: int = 0) -> tuple[int, ...]:
    """Keep complete rows together and include a short final row when needed.

    For unpadded pretraining these budgets count exact next-token targets.
    Non-packed SFT uses a length bucket with an approximate token budget.
    """
    if min(step, micro) < 1 or row < 0:
        raise ValueError("token budgets must be positive and row width nonnegative")
    width = min(row, micro) if row else 1
    capacity = micro // width * width
    n, tail = divmod(step, capacity)
    whole = tail // width * width
    return (capacity,) * n + tuple(k for k in (whole, tail - whole) if k)


def check_init_checkpoint(path: str, config) -> None:
    """Fail fast when ``init_checkpoint`` does not fit ``model_config``.

    ``_load_mlx_from_checkpoint`` silently starts from random weights when the
    file is missing.  A mismatched topology or vocabulary would instead fail
    deep inside ``load_state_dict``, so both are checked here.
    """
    from chronos.model.checkpoint import SNIFFABLE_TOPOLOGY_FIELDS, UNSNIFFABLE_REQUIRED_FIELDS, read_checkpoint_config
    if not os.path.isfile(path):
        raise FileNotFoundError(f"init_checkpoint not found: {path}")
    saved, _ = read_checkpoint_config(path)
    if not saved:
        return                                   # no sidecar: load_state_dict_controlled still checks shapes
    keys = SNIFFABLE_TOPOLOGY_FIELDS + UNSNIFFABLE_REQUIRED_FIELDS + (
        "recurrent_depth", "prelude_layers", "coda_layers", "recurrent_attention_mode", "recurrent_order",
        "rope_layout", "embedding_scale", "recurrent_dt_param", "recurrent_dt_min", "recurrent_dt_max")
    diff = {k: (saved[k], getattr(config, k, None)) for k in keys
            if k in saved and saved[k] is not None and saved[k] != getattr(config, k, None)}
    if diff:
        raise ValueError(f"init_checkpoint {path} does not match model_config: "
                         + ", ".join(f"{k}: checkpoint {a!r} vs spec {b!r}" for k, (a, b) in diff.items()))


class LongRun:
    def __init__(self, spec: RunSpec, log=print):
        from chronos.model.config import ChronosConfig
        from chronos.mlx.model import ChronosMLXModel
        from chronos.mlx.training.optim import build_optimizer
        from chronos.mlx.training.trainer import _load_mlx_from_checkpoint
        for phase in spec.phases:
            if phase.steps is not None and (
                type(phase.steps) is not int or phase.steps <= 0 or spec.schedule not in {"step", "steps"}
            ):
                raise ValueError("phase steps require a positive integer and schedule='step'")
        self.spec, self.log = spec, log
        os.makedirs(spec.run_dir, exist_ok=True)
        self.config = ChronosConfig(**spec.model_config)
        # MLX free-buffer cache bound, set before the model exists: recipe
        # ``extra.mlx_cache_limit_gb`` (GiB) may lower min(RAM/8, 16 GiB).
        from chronos.mlx.memory import apply_cache_limit
        self.cache_limit = apply_cache_limit((spec.extra or {}).get("mlx_cache_limit_gb"), log=log, force=True)
        import torch
        torch.manual_seed(spec.seed)        # reproducible initialization (built in Torch, then converted)
        mx.random.seed(spec.seed)
        resume_file = os.path.join(spec.run_dir, "checkpoints", "latest.state.pkl")
        self._awaiting_resume = os.path.isfile(resume_file)
        init = None if self._awaiting_resume else spec.init_checkpoint
        if init:
            init = os.path.abspath(os.path.expanduser(init))
            check_init_checkpoint(init, self.config)
        self.model = _load_mlx_from_checkpoint(self.config, init, dtype_name=spec.dtype)
        self.model.train()
        self.optimizer = build_optimizer(self.config, learning_rate=0.0, weight_decay=spec.phases[0].weight_decay,
                                         run_dir=spec.run_dir)
        self.optimizer.init(self.model.trainable_parameters())
        self.state = {"phase_index": 0, "phase_step": 0, "phase_total": None, "elapsed_s": 0.0,
                      "wall_s": 0.0,
                      "tokens_seen": 0, "phase_tokens_per_s": {}, "rng": {}, "best_valid": {}}
        self.metrics_path = os.path.join(spec.run_dir, "metrics.jsonl")
        self.ckpt_dir = os.path.join(spec.run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        from chronos.mlx.training import telemetry
        self.telemetry = telemetry
        self.heartbeat = telemetry.Heartbeat(spec.run_dir)
        self.precision = getattr(self.model, "_chronos_precision", None)
        # mx.compile of the micro step: recipe ``extra.mlx_compile`` (auto|on|off),
        # else CHRONOS_MLX_COMPILE, else auto.
        from chronos.mlx.training.compiled import env_mode
        self.compile_mode = env_mode(str((spec.extra or {}).get("mlx_compile") or "auto"))
        self.runtime = telemetry.runtime_info(self.model, spec, self.precision)
        if self.cache_limit is not None:
            self.runtime["mlx_cache_limit_gb"] = self.cache_limit["limit_gb"]
            self.runtime["mlx_cache_limit"] = {k: v for k, v in self.cache_limit.items() if k != "requested"}
        self.parameters_path = os.path.join(spec.run_dir, "parameters.jsonl")
        if not self._awaiting_resume:
            self._write_run_metadata()

    def _write_run_metadata(self):
        # A failed resume must leave the recipe used by the intact
        # checkpoint available to the inspector and the next restart.
        self.telemetry._atomic_json(os.path.join(self.spec.run_dir, "run_spec.json"), asdict(self.spec))
        try:
            self.telemetry._atomic_json(os.path.join(self.spec.run_dir, "runtime.json"), self.runtime)
        except OSError:
            pass
        self.heartbeat.beat("starting", precision=self.runtime["precision"].get("compute"),
                            code=self.runtime["code"]["sha256"])

    # ---- persistence -------------------------------------------------------
    def save_state(self, tag="latest"):
        if getattr(self, "_run_start", None) is not None:
            self.state["wall_s"] = time.monotonic() - self._run_start
        source = getattr(self, "_active_source", None)
        if source is not None:
            # At a phase boundary phase_index already points to the NEXT
            # phase. The generator still belongs to the phase just completed.
            self.state["rng"][self._active_source_name] = source.rng_state()

        path = os.path.join(self.ckpt_dir, f"{tag}.state.pkl")
        params = self.model.parameters()
        payload = {"state": self.state, "model_settings": _resume_settings(self.config),
                   "seed": self.spec.seed,
                   "params": _snapshot_arrays(params), "dtypes": _snapshot_dtypes(params),
                   "optimizer": _optimizer_snapshot(self.optimizer)}
        def write(tmp):
            with open(tmp, "wb") as fh:
                pickle.dump(payload, fh, protocol=5)
                if hasattr(self.optimizer, "write_pages"):
                    self.optimizer.write_pages(fh)
        _atomic_write(path, write)
        return path

    def try_resume(self) -> bool:
        from chronos.mlx.training.optim import build_optimizer
        path = os.path.join(self.ckpt_dir, "latest.state.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as fh:
            payload = pickle.load(fh)  # written by this run; not untrusted input
            if payload.get("seed", self.spec.seed) != self.spec.seed:
                raise ValueError("resume seed changed: reuse the training seed or initialize from exported weights")
            saved = payload["state"]
            pi = saved["phase_index"]
            if pi < len(self.spec.phases):
                target = self.spec.phases[pi].steps
                if target is not None and (saved["phase_total"] not in (None, target)
                                           or saved["phase_step"] > target):
                    raise ValueError("resume step budget differs from the saved training schedule")
            expected = _resume_settings(self.config)
            changed = [k for k, v in payload.get("model_settings", {}).items() if expected.get(k) != v]
            if changed:
                raise ValueError(f"resume model settings changed: {', '.join(changed)}. "
                                 "Use the original recipe or initialize a new run from exported weights.")
            _verify_arrays("model", self.model.parameters(), payload["params"], payload["dtypes"])
            # Validate the whole optimizer, including the last SSD page,
            # before publishing any new weights, counters or moments.
            candidate = build_optimizer(self.config, learning_rate=0.0,
                                        weight_decay=self.spec.phases[0].weight_decay, run_dir=self.spec.run_dir)
            _optimizer_restore(candidate, self.model, payload["optimizer"], fh)
        restored = _restore_arrays(payload["params"], payload["dtypes"])
        state = payload["state"]
        mx.eval(restored, candidate.state)
        self.model.update(restored)
        self.state, self.optimizer = state, candidate
        if self._awaiting_resume:
            self._write_run_metadata()
            self._awaiting_resume = False
        self.log(f"[run] resumed phase={self.state['phase_index']} step={self.state['phase_step']} "
                 f"elapsed={self.state['elapsed_s'] / 3600:.2f}h")
        return True

    def export_checkpoint(self, name: str, stage: str):
        from chronos.mlx.training.trainer import _save_mlx_checkpoint
        out = os.path.join(self.spec.run_dir, f"{name}.pth")
        _save_mlx_checkpoint(self.model, self.config, out, stage=stage,
                             tokenizer_path=os.path.abspath(self.spec.tokenizer_dir))
        return out

    def _emit(self, record: dict):
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(self.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _beat(self, state: str | None = None, **fields):
        st = self.state
        phases = self.spec.phases
        pi = min(int(st.get("phase_index", 0)), len(phases) - 1)
        run_start = getattr(self, "_run_start", None)
        self.heartbeat.beat(
            state, phase=phases[pi].name if st.get("phase_index", 0) < len(phases) else "done",
            phase_index=int(st.get("phase_index", 0)), step=int(st.get("phase_step", 0)), total=st.get("phase_total"),
            phase_wall_s=st.get("phase_wall_s"), phase_budget_s=st.get("phase_budget_s"),
            run_wall_s=(time.monotonic() - run_start) if run_start is not None else st.get("wall_s"),
            tokens_seen=st.get("tokens_seen"), tokens_processed=st.get("tokens_processed"),
            rollbacks=int(st.get("rollbacks", 0)), lr_scale=float(st.get("lr_scale", 1.0)),
            best_valid=st.get("best_valid"), **fields)

    def _tensor_telemetry(self, phase, step: int, grads, before, accum: int, lr: float, norm: float,
                          routes: RoutingCounts | None = None):
        """One ``parameters.jsonl`` row: per-tensor weight RMS/|max|, pre-clip
        gradient RMS, relative update, per-group norms, expert grid, routing."""
        tel = self.telemetry
        t0 = time.monotonic()
        params = dict(tree_flatten(self.model.parameters()))
        stats = tel.tensor_stats(params, dict(tree_flatten(grads)) if grads is not None else None,
                                 dict(tree_flatten(before)) if before is not None else None,
                                 grad_scale=1.0 / max(1, accum))
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": phase.name, "step": step, "lr": lr,
               "grad_norm": norm, **stats, "experts": tel.expert_table(stats["tensors"]),
               "routing": tel.routing_snapshot(self.model, counts=routes)}
        row["telemetry_s"] = round(time.monotonic() - t0, 3)
        with open(self.parameters_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    # ---- training ----------------------------------------------------------
    def _loss_fn(self, model, ids, labels, token_mask=None):
        """CE on supervised labels + Chronos regularizers; ``token_mask`` ``[B, S]``
        (1 = real token) keeps right-padding out of the router regularizers."""
        from chronos.mlx.training.trainer import _chronos_regularized_loss, draft_exit_kl, draft_exit_logits, lm_ce
        draft = draft_exit_logits(model, ids, model.config)       # None unless draft_exit_kl_coef > 0
        ce, lookahead, logits = lm_ce(model, ids, labels, aligned=True, need_logits=draft is not None,
                                      token_mask=token_mask)
        # Labels here are pre-aligned with the logits (no shift).
        draft_kl = None if draft is None else draft_exit_kl(draft, logits, labels != -100)
        return _chronos_regularized_loss(model, ce, lookahead, model.config, metrics={"ce": ce, "primary": ce},
                                         draft_kl=draft_kl, token_mask=token_mask, input_ids=ids)

    def _source(self, phase: PhaseSpec):
        if phase.name == "pretrain":
            return PretrainSource(self.spec.shards_dir, max([int(phase.seq_len)] + [int(n) for _, n in (phase.seq_len_curriculum or [])]), self.spec.seed)
        return SFTSource(self.spec.shards_dir, self.spec.seed, pack_len=phase.seq_len if phase.pack_sft else 0)

    def _micro_step(self, grad_fn, ids, labels):
        mask = token_mask_for(labels)
        loss, grads = grad_fn(self.model, mx.array(ids, dtype=mx.int32), mx.array(labels, dtype=mx.int32),
                              None if mask is None else mx.array(mask))
        return loss, grads

    def _apply(self, grads, normalizer, phase, lr):
        from chronos.mlx.training.trainer import _scale_grads
        if normalizer <= 0:
            raise ValueError("optimizer step contains no supervised tokens")
        grads = _scale_grads(grads, 1.0 / normalizer)
        grads, norm = optim.clip_grad_norm(grads, phase.grad_clip if phase.grad_clip > 0 else float("inf"))
        self.optimizer.learning_rate = lr
        self.optimizer.weight_decay = phase.weight_decay
        self.optimizer.update(self.model, grads)
        return norm

    def _validate(self, source, phase, n_batches=8) -> float:
        from chronos.mlx.training.trainer import validation_nll
        was_training = self.model.training
        self.model.eval()
        total, count = 0.0, 0
        try:
            for ids, labels in source.valid_batches(n_batches, phase.micro_tokens):
                nll, n = validation_nll(self.model, ids, labels, aligned=True)
                total += nll
                count += n
        finally:
            self.model.train(was_training)
        if not count:
            raise ValueError("validation batches contain no supervised tokens")
        return total / count

    def run_phase(self, pi: int, deadline_s: float, max_steps: int | None = None):
        """Train phase ``pi`` until its step total, its deadline, or ``max_steps``
        more optimizer updates (used by tests and staged runs)."""
        from chronos.mlx.training.trainer import _add_grads, _check_ids_in_vocab, _collect_router_probs
        phase = self.spec.phases[pi]
        if phase.steps is not None:
            self.state["phase_total"] = phase.steps
        source = self._source(phase)
        if self.state["rng"].get(phase.name):
            source.set_rng_state(self.state["rng"][phase.name])
        if getattr(self, "_grad_fn", None) is None:   # one compiled step (and its graphs) per run
            from chronos.mlx.training.compiled import make_grad_fn
            self._grad_fn = make_grad_fn(self.model, self._loss_fn, mode=self.compile_mode, log=self.log)
        grad_fn = self._grad_fn
        controller = self.model.recurrent_controller
        top_k = int(self.config.num_experts_per_tok)
        t_phase = time.monotonic()
        last_ckpt = last_val = time.monotonic()
        window_tokens, window_processed, window_t = 0, 0, time.monotonic()
        self._active_source = source
        self._active_source_name = phase.name
        stop_at = None if max_steps is None else self.state["phase_step"] + int(max_steps)
        if self.state["phase_step"] == 0 and not self.state.get("phase_budget_s"):
            self.state["phase_budget_s"] = max(1.0, deadline_s - time.monotonic())
            self.state["phase_wall_s"] = 0.0
        last_wall = time.monotonic()
        last_tensors = -math.inf                    # first update after (re)start is sampled
        tensor_every = float(getattr(self.spec, "tensor_stats_every_s", 0.0) or 0.0)
        self._emit({"phase": phase.name, "event": "phase_start", "step": self.state["phase_step"],
                    "deadline_h": round((deadline_s - time.monotonic()) / 3600, 3)})
        self._beat("running")
        while True:
            step, total = self.state["phase_step"], self.state["phase_total"]
            if total is not None and step >= total and self.spec.schedule != "time":
                break
            if stop_at is not None and step >= stop_at:
                self.state["rng"][phase.name] = source.rng_state()
                return
            if time.monotonic() >= deadline_s:
                self.log(f"[run] phase {phase.name} reached its wall-clock budget at step {step}")
                if phase.steps is not None:
                    # Leave the phase open so an extended wall budget can
                    # resume the same sequence of optimizer updates.
                    self.state["rng"][phase.name] = source.rng_state()
                    return
                break
            now_wall = time.monotonic()
            self.state["phase_wall_s"] = self.state.get("phase_wall_s", 0.0) + (now_wall - last_wall)
            last_wall = now_wall
            time_based = self.spec.schedule == "time" and self.state.get("phase_budget_s")
            progress = (self.state["phase_wall_s"] / self.state["phase_budget_s"]) if time_based else \
                step / max(total or 1_000_000, 1)
            controller.set_training_progress(int(progress * 1_000_000), 1_000_000)
            width = (curriculum_seq_len(phase, progress) if phase.name == "pretrain"
                     else phase.seq_len if phase.pack_sft else 0)
            if phase.name == "pretrain" and phase.seq_len_curriculum:
                source.set_seq_len(width)
            budgets = micro_budgets(phase.tokens_per_step, phase.micro_tokens, width)
            # MLX's global RNG (cache-miss simulation, dropout) cannot be
            # snapshotted, so make each step's randomness a pure function of
            # (seed, phase, step, rollbacks): resume is then bit-exact.
            rb = int(self.state.get("rollbacks", 0))
            step_seed = (self.spec.seed * 1_000_003 + pi * 100_003 + step + rb * 7_919) % (2 ** 31)
            mx.random.seed(step_seed)
            if time_based:
                lr = lr_at_fraction(progress, phase.peak_lr, phase.warmup_fraction, phase.min_lr_ratio, step)
            else:
                lr = lr_at(step, total or 1_000_000, phase.peak_lr, phase.warmup_fraction, phase.min_lr_ratio)
            lr *= float(self.state.get("lr_scale", 1.0))
            t0 = time.monotonic()
            acc, tokens, processed, loss_sum = None, 0, 0, mx.zeros(())
            # Routing telemetry covers the whole step (every micro-batch, real
            # tokens only), counted only on steps that are logged or sampled.
            will_log = (step + 1) % self.spec.log_every_steps == 0 or step < 3
            want_tensors = tensor_every > 0 and time.monotonic() - last_tensors >= tensor_every
            routes = RoutingCounts() if will_log or want_tensors else None
            # One recurrent depth per optimizer step: jitter samples per step, not per micro-batch, so a step's
            # gradient accumulation and router telemetry share one architecture (virtual-layer count).
            normalizer, components = 0, {}
            with controller.training_step(self.config, step_seed):
                for budget in budgets:
                    ids, labels = source.batch(budget)
                    _check_ids_in_vocab(ids, int(self.model.config.vocab_size), "longrun batch")
                    _check_ids_in_vocab(labels, int(self.model.config.vocab_size), "longrun targets", ignore_index=-100)
                    n = int((labels != -100).sum())
                    if not n:
                        continue
                    loss, grads = self._micro_step(grad_fn, ids, labels)
                    if routes is not None:
                        routes.add(_collect_router_probs(self.model), top_k, token_mask_for(labels), model=self.model)
                    # CE is a mean over target tokens. Short SFT replies should
                    # not have the same gradient weight as long micro-batches.
                    weight = n if len(budgets) > 1 else 1
                    normalizer += weight
                    acc = _add_grads(acc, grads, weight)
                    loss_sum = loss_sum + loss.astype(mx.float32) * weight
                    if will_log:
                        for key, value in getattr(self.model, "_last_loss_components", {}).items():
                            components[key] = components.get(key, 0.0) + value * weight
                    tokens += n
                    processed += int(ids.size)
                    mx.eval(acc, loss_sum, components)
            # Tensor telemetry keeps references to the pre-update weights (MLX
            # arrays are immutable: no copy) and the FP32 accumulated grads.
            before = self.model.parameters() if want_tensors else None
            norm = self._apply(acc, normalizer, phase, lr)
            mx.eval(self.model.parameters(), self.optimizer.state, norm)
            dt = time.monotonic() - t0
            if (not math.isfinite(float(norm.item())) or not math.isfinite(float(loss_sum.item()))
                    or not getattr(self.optimizer, "paged_finite", True)):
                # Restore the last snapshot but keep wall-clock progress, halve
                # the LR and change the data/RNG stream so the failing step is
                # not replayed verbatim.
                keep = {k: self.state.get(k) for k in ("phase_wall_s", "phase_budget_s")}
                rollbacks = int(self.state.get("rollbacks", 0)) + 1
                lr_scale = max(0.125, float(self.state.get("lr_scale", 1.0)) * 0.5)
                self.log(f"[run] non-finite step {step}; rollback #{rollbacks}, lr_scale={lr_scale}")
                if not self.try_resume():
                    raise FloatingPointError("non-finite loss before first snapshot")
                self.state.update(keep, rollbacks=rollbacks, lr_scale=lr_scale)
                if phase.steps is not None:
                    self.state["phase_total"] = phase.steps
                if self.state["rng"].get(phase.name):
                    source.set_rng_state(self.state["rng"][phase.name])
                source.batch(phase.micro_tokens)          # skip ahead in the data stream
                if rollbacks > 8:
                    raise FloatingPointError("too many non-finite rollbacks")
                self._emit({"phase": phase.name, "event": "rollback", "step": step, "rollbacks": rollbacks,
                            "lr_scale": lr_scale})
                self._beat("running", last_rollback=time.time())
                last_wall = time.monotonic()
                continue
            self.state["phase_step"] = step + 1
            if want_tensors:
                try:
                    self._tensor_telemetry(phase, step + 1, acc, before, normalizer, lr, float(norm.item()),
                                           routes=routes)
                except Exception as exc:  # noqa: BLE001 - telemetry must never stop training
                    self.log(f"[telemetry] tensor stats skipped: {exc!r}")
                last_tensors = time.monotonic()
            before = None
            self.state["tokens_seen"] += tokens
            self.state["tokens_processed"] = self.state.get("tokens_processed", 0) + processed
            self.state["elapsed_s"] += dt
            window_tokens += tokens
            window_processed += processed
            refresh_eta = self.spec.schedule == "time" and (step + 1) % 50 == 0
            if (total is None and step + 1 >= 6) or refresh_eta:
                # Throughput probe (first time) or ETA refresh (time schedule).
                tps = window_tokens / max(time.monotonic() - window_t, 1e-6)
                remaining = max(0.0, deadline_s - time.monotonic())
                self.state["phase_total"] = step + 1 + int(remaining * tps / max(tokens, 1) * 0.97)
                if phase.name not in self.state["phase_tokens_per_s"]:
                    self.log(f"[run] {phase.name}: {tps:,.0f} tok/s → ~{self.state['phase_total']} steps "
                             f"(~{self.state['phase_total'] * tokens / 1e9:.2f}B tokens)")
                self.state["phase_tokens_per_s"][phase.name] = tps
            if will_log:
                comps = {k: round(float(v.item()) / normalizer, 5) for k, v in components.items()}
                rec = {"phase": phase.name, "step": step + 1, "total": self.state["phase_total"],
                       "lr": lr, "grad_norm": float(norm.item()), "loss": float(loss_sum.item()) / normalizer,
                       "tokens_per_s": window_tokens / max(time.monotonic() - window_t, 1e-6),
                       "processed_tokens_per_s": window_processed / max(time.monotonic() - window_t, 1e-6),
                       "tokens_processed": self.state["tokens_processed"],
                       "tokens_seen": self.state["tokens_seen"], "step_s": dt,
                       "peak_mem_gb": mx.get_peak_memory() / 1e9, "active_mem_gb": mx.get_active_memory() / 1e9,
                       "cache_mem_gb": mx.get_cache_memory() / 1e9,
                       "phase_wall_s": self.state.get("phase_wall_s"), "phase_budget_s": self.state.get("phase_budget_s"),
                       "lr_scale": float(self.state.get("lr_scale", 1.0)), "rollbacks": int(self.state.get("rollbacks", 0)),
                       **comps, **recurrent_metrics(getattr(self.model, "last_recurrent_state", None)),
                       **(routes.summary(top_k) if routes is not None else {})}
                if hasattr(self.optimizer, "paged_finite"):
                    rec["optimizer_paging"] = dict(self.optimizer.stats)
                self._emit(rec)
                self.log(f"[{phase.name}] {step + 1}/{self.state['phase_total']} loss={rec['loss']:.4f} "
                         f"ce={comps.get('primary_loss', 0):.4f} gn={rec['grad_norm']:.2f} lr={lr:.2e} "
                         f"{rec['tokens_per_s']:,.0f} tok/s depth={rec.get('rec_depth_mean', 0):.2f}")
                window_tokens, window_processed, window_t = 0, 0, time.monotonic()
                self._beat("running", last={k: rec.get(k) for k in (
                    "loss", "primary_loss", "grad_norm", "lr", "tokens_per_s", "step_s", "peak_mem_gb",
                    "active_mem_gb", "rec_depth_mean", "load_cv")})
            now = time.monotonic()
            if now - last_val >= self.spec.validate_every_s:
                self._beat("evaluating")
                self._periodic_eval(source, phase)
                last_val = time.monotonic()
                self._beat("running")
            if now - last_ckpt >= self.spec.checkpoint_every_s:
                self._beat("checkpointing")
                self.state["rng"][phase.name] = source.rng_state()
                self.save_state()
                last_ckpt = time.monotonic()
                self._beat("running", last_checkpoint=time.time())
        self.state["rng"][phase.name] = source.rng_state()
        self._beat("evaluating")
        self._periodic_eval(source, phase)
        self.export_checkpoint(f"{self.spec.export_prefix}_{phase.name}", stage=phase.name)
        self._emit({"phase": phase.name, "event": "phase_end", "step": self.state["phase_step"],
                    "tokens_seen": self.state["tokens_seen"]})

    def _periodic_eval(self, source, phase):
        ce = self._validate(source, phase)
        rec = {"phase": phase.name, "step": self.state["phase_step"], "event": "validation", "valid_ce": ce,
               "valid_ppl": math.exp(min(ce, 30))}
        rec.update(self._safe_task_eval(phase.name, final=False))
        best = self.state["best_valid"].get(phase.name)
        if best is None or ce < best:
            self.state["best_valid"][phase.name] = ce
            self.export_checkpoint(f"{self.spec.export_prefix}_{phase.name}.best", stage=phase.name)
        self._emit(rec)
        self.log(f"[eval] {json.dumps(rec, ensure_ascii=False)}")

    # ---- task hooks (overridden by task extensions) --------------------------
    def task_eval(self, phase_name: str, n: int, *, final: bool = False) -> dict:
        """Task metrics for the current weights; the kernel itself has none.

        ``n`` comes from ``eval_samples_for`` (never 0: a zero count skips the call).
        Return flat ``{metric_key: number}``; the keys land in the
        ``validation`` / ``final`` rows of ``metrics.jsonl``.  Use
        ``write_samples`` for example outputs and ``generate`` for decoding.
        """
        return {}

    def eval_samples_for(self, phase_name: str, *, final: bool) -> int:
        """Sample count for ``task_eval`` (per phase in task extensions)."""
        return int((self.spec.final_eval_samples if final else self.spec.eval_samples) or 0)

    def _safe_task_eval(self, phase_name: str, *, final: bool, n: int | None = None) -> dict:
        n = self.eval_samples_for(phase_name, final=final) if n is None else int(n)
        if n <= 0:
            return {}
        self.model.eval()
        try:
            return dict(self.task_eval(phase_name, n, final=final) or {})
        except Exception as exc:  # noqa: BLE001 - a task metric must not stop training
            self.log(f"[eval] task_eval skipped: {exc!r}")
            return {"task_eval_error": f"{type(exc).__name__}: {exc}"[:200]}
        finally:
            self.model.train()

    def _tokenizer(self):
        if not hasattr(self, "_tok"):
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(os.path.join(self.spec.tokenizer_dir, "tokenizer.json"))
        return self._tok

    def generate(self, prompt_ids: list[int], limit: int, stop_ids=()) -> list[int]:
        """Greedy continuation with the KV cache (no sampling, no penalty)."""
        stop = set(int(i) for i in stop_ids)
        logits, _, cache = self.model(mx.array([prompt_ids], dtype=mx.int32))
        out = []
        for _ in range(int(limit)):
            nxt = int(mx.argmax(logits[0, -1]).item())
            if nxt in stop:
                break
            out.append(nxt)
            logits, _, cache = self.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
        return out

    def write_samples(self, rows: list[dict]) -> None:
        """Append example outputs to ``samples.jsonl`` (any keys; the monitor shows them)."""
        if not rows:
            return
        phase = self.spec.phases[min(self.state["phase_index"], len(self.spec.phases) - 1)].name
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(os.path.join(self.spec.run_dir, "samples.jsonl"), "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"time": stamp, "phase": phase, "step": self.state["phase_step"], **r},
                                    ensure_ascii=False) + "\n")

    def pinned_modules(self) -> tuple[str, ...]:
        """Modules imported at start so source edits during a long run cannot
        change the code that evaluates it; extensions add theirs."""
        return ("tokenizers", "chronos.data.shards", "chronos.mlx.training.inspect_checkpoint")

    # ---- whole run -----------------------------------------------------------
    def run(self):
        import importlib
        for name in self.pinned_modules():
            importlib.import_module(name)
        try:
            return self._run()
        except KeyboardInterrupt:
            self._beat("stopped", error="interrupted")
            raise
        except BaseException as exc:
            self._beat("failed", error=f"{type(exc).__name__}: {exc}"[:800])
            raise

    def _run(self):
        resumed = self.try_resume()
        if resumed:
            self._emit({"phase": self.spec.phases[min(self.state["phase_index"], len(self.spec.phases) - 1)].name,
                        "event": "resume", "step": self.state["phase_step"],
                        "wall_h": round(self.state.get("wall_s", 0.0) / 3600, 3), "code": self.runtime["code"]["sha256"]})
        budget_s = self.spec.budget_hours * 3600 * (1 - self.spec.eval_reserve_fraction)
        # Wall time already spent (including eval/checkpoint I/O) before a resume.
        start = time.monotonic() - (self.state.get("wall_s", 0.0) if resumed else 0.0)
        self._run_start = start
        phase_end = start
        for pi, phase in enumerate(self.spec.phases):
            phase_end += budget_s * phase.budget_fraction
            if pi < self.state["phase_index"]:
                continue
            self.log(f"[run] phase {phase.name}: deadline in {(phase_end - time.monotonic()) / 3600:.2f}h")
            self.run_phase(pi, phase_end)
            if phase.steps is not None and self.state["phase_step"] < phase.steps:
                self.save_state()
                paused = {"event": "paused", "phase": phase.name, "step": self.state["phase_step"],
                          "total": phase.steps, "reason": "time_budget", "tokens_seen": self.state["tokens_seen"]}
                self._emit(paused)
                self._beat("stopped", last=paused)
                self.log("[run] saved the incomplete phase. Increase --budget-hours to resume.")
                return paused
            self.state.update(phase_index=pi + 1, phase_step=0, phase_total=None,
                              phase_budget_s=None, phase_wall_s=0.0, lr_scale=1.0)
            self.save_state()
        self._beat("evaluating")
        final = {"event": "final", "tokens_seen": self.state["tokens_seen"],
                 "hours": round((time.monotonic() - start) / 3600, 2)}
        phase = self.spec.phases[-1].name if self.spec.phases else ""
        final.update(self._safe_task_eval(phase, final=True))
        self._emit(final)
        self._beat("finished", final=final)
        self.log(f"[run] done: {json.dumps(final, ensure_ascii=False)}")
        return final


PATH_KEYS = ("run_dir", "shards_dir", "tokenizer_dir", "init_checkpoint")


def load_spec(path: str, budget_hours: float | None = None, *, spec_cls=None, extra_path_keys=()) -> RunSpec:
    """Read a RunSpec JSON.

    Relative paths (``PATH_KEYS`` and ``extra.<extra_path_keys>``) resolve
    against the recipe's folder, so a recipe can travel with its data.  Keys
    starting with ``_`` are comments.  Any other unknown key is an error: it
    usually belongs to a task extension's own spec class (``spec_cls``).
    """
    spec_cls = spec_cls or RunSpec
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as fh:
        document = json.load(fh)
    raw = {k: v for k, v in document.items() if not k.startswith("_")}

    def resolve(v):
        return v if not v or os.path.isabs(v) else os.path.normpath(os.path.join(base, os.path.expanduser(v)))

    for key in PATH_KEYS:
        if raw.get(key):
            raw[key] = resolve(raw[key])
    extra = dict(raw.get("extra") or {})
    for key in extra_path_keys:
        if extra.get(key):
            extra[key] = resolve(extra[key])
    raw["extra"] = extra
    unknown = sorted(set(raw) - set(spec_cls.__dataclass_fields__))
    if unknown:
        # An extension can identify its CLI without importing task code here.
        # This comment is only used in the diagnostic, never executed.
        name = document.get("_runner")
        hint = (f" ({name})" if isinstance(name, str)
                and re.fullmatch(r"chronos-[a-z0-9-]{1,48} run", name) else "")
        raise ValueError(f"{path}: unknown RunSpec keys {unknown}. Task-specific keys need the "
                         f"task's runner{hint} that supplies its own RunSpec class")
    raw["phases"] = [PhaseSpec(**p) for p in raw["phases"]]
    spec = spec_cls(**raw)
    if budget_hours is not None:
        spec.budget_hours = float(budget_hours)
    return spec


def main(argv=None, *, runner_cls=None, spec_cls=None, extra_path_keys=(), description=None,
         prepare=None) -> int:
    """CLI for a time-budgeted run; task extensions pass their own runner/spec classes
    (``prepare(spec, args)`` may adjust the spec after loading)."""
    import argparse
    runner_cls = runner_cls or LongRun
    parser = argparse.ArgumentParser(description=description or "Time-budgeted Chronos MLX training run")
    parser.add_argument("--spec", required=True, help="RunSpec JSON (paths may be relative to it)")
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="smoke test: this many updates per phase, then the closing eval (no full budget)")
    parser.add_argument("--run-dir", default=None, help="override the recipe's run_dir (e.g. a smoke-test folder)")
    args = parser.parse_args(argv)
    spec = load_spec(args.spec, args.budget_hours, spec_cls=spec_cls, extra_path_keys=extra_path_keys)
    if args.run_dir:
        spec.run_dir = os.path.abspath(args.run_dir)
    if prepare is not None:
        prepare(spec, args)
    if args.max_steps is not None:
        if args.max_steps <= 0:
            parser.error("--max-steps must be positive")
        if os.path.isfile(os.path.join(spec.run_dir, "checkpoints", "latest.state.pkl")):
            parser.error("smoke tests require a separate --run-dir from the resumable training run")
    run = runner_cls(spec, log=lambda m: print(m, flush=True))
    if args.max_steps is None:
        run.run()
        return 0
    deadline = time.monotonic() + spec.budget_hours * 3600
    for pi in range(len(spec.phases)):
        run.state.update(phase_index=pi, phase_step=0, phase_total=None, phase_budget_s=None, phase_wall_s=0.0)
        run.run_phase(pi, deadline, max_steps=args.max_steps)
    last = spec.phases[-1].name
    n = min(run.eval_samples_for(last, final=True), 4)
    if n > 0:                                      # smoke: errors surface instead of being logged
        run.model.eval()
        print(json.dumps(run.task_eval(last, n, final=True), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
