"""MLX execution of the Chronos recurrent controller and ACT mixture."""
import random
from contextlib import contextmanager
import mlx.core as mx
import mlx.nn as nn


class RecurrentControllerMLX(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, depth, groups = config.hidden_size, config.recurrent_depth, config.recurrent_groups
        self.loop_embeddings = mx.zeros((depth, h))
        self.group_embeddings = mx.zeros((groups, h))
        from chronos.model.recurrent import _dt_raw_init   # same raw->dt init as Torch (inverts sigmoid)
        self.step_sizes = mx.full((groups,), _dt_raw_init(str(getattr(config, "recurrent_dt_param", "clamp")),
            config.recurrent_dt_init, config.recurrent_dt_min, config.recurrent_dt_max))
        self.halting_norm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.halting_head = nn.Linear(h, 1)
        self.halting_head.weight = mx.zeros((1, h))
        self.halting_head.bias = mx.full((1,), -1.0)
        self.training_progress = 0.0

    def set_training_progress(self, step, total):
        self.training_progress = min(1.0, max(0.0, step / max(total, 1)))

    def adaptive_active(self, cfg, training):
        if not cfg.adaptive_halting or cfg.recurrent_strategy == "fixed":
            return False
        if not training:
            return True
        if cfg.depth_schedule in {"fixed", "constant", "off"}:
            return False
        return (cfg.depth_schedule in {"adaptive", "act", "on"}
                or self.training_progress >= cfg.depth_schedule_warmup_fraction)

    def execution_depth(self, cfg, training):
        pinned = getattr(self, "_pinned_depth", None)
        if pinned is not None and training:
            return pinned          # sampled once per step by a compiled training step
        step_depth = getattr(self, "_step_depth", None)
        if step_depth is not None and training:
            return step_depth      # one depth per optimizer step; all micro-batches of the step share it
        ceiling = cfg.recurrent_depth if training else cfg.max_inference_depth
        if not training or cfg.recurrent_strategy == "fixed" or cfg.recurrent_depth_jitter == 0:
            return ceiling
        warmup = min(.99, max(0.0, cfg.depth_schedule_warmup_fraction))
        progress = max(0.0, (self.training_progress - warmup) / (1-warmup))
        high = cfg.min_recurrent_depth + round((ceiling-cfg.min_recurrent_depth)*progress)
        low = max(cfg.min_recurrent_depth, high-round((high-cfg.min_recurrent_depth)*cfg.recurrent_depth_jitter))
        return getattr(self, "_depth_rng", random).randint(low, high)

    @contextmanager
    def training_step(self, cfg, seed):
        """One reproducible depth per update, including after checkpoint resume."""
        previous = getattr(self, "_step_depth", None)
        old_rng = getattr(self, "_depth_rng", random)
        object.__setattr__(self, "_depth_rng", random.Random(seed))
        try:
            object.__setattr__(self, "_step_depth", self.execution_depth(cfg, True))
            yield
        finally:
            object.__setattr__(self, "_step_depth", previous)
            object.__setattr__(self, "_depth_rng", old_rng)

    def condition(self, x, step, group):
        return x + self.loop_embeddings[min(step, self.loop_embeddings.shape[0]-1)][None, None, :] + self.group_embeddings[group][None, None, :]

    def contract(self, before, after, group, cfg):
        raw = self.step_sizes[group]
        lo, hi = cfg.recurrent_dt_min, cfg.recurrent_dt_max
        fp32 = getattr(cfg, "recurrent_accumulation", "float32") == "float32"
        if fp32 and lo == hi == 1.0:
            return after
        if fp32:
            raw = raw.astype(mx.float32)
        if lo == hi:
            dt = raw * 0 + lo
        elif str(getattr(cfg, "recurrent_dt_param", "clamp")) == "sigmoid":
            dt = lo + (hi - lo) * mx.sigmoid(raw)
        else:
            # Value of mx.clip, but gradient 1 on the bounds too (torch.clamp does; mx.clip gives 0 at x == lo or hi).
            inside = (raw >= lo) & (raw <= hi)
            dt = mx.where(inside, raw, mx.stop_gradient(mx.clip(raw, lo, hi)))
        if fp32:
            return (before.astype(mx.float32) * (1 - dt) + after.astype(mx.float32) * dt).astype(after.dtype)
        return before + dt.astype(after.dtype)*(after-before)

    def halt_probability(self, x):
        return mx.sigmoid(self.halting_head(self.halting_norm(x)).squeeze(-1).astype(mx.float32))


def auxiliary_state(states, probabilities, minimum, threshold, token_mask=None, *, fp32_mix=True):
    # A draft forward may run fewer iterations than ``min_recurrent_depth``;
    # the last executed state must still receive the remaining mass (Torch parity).
    minimum = min(int(minimum), len(states))
    target = min(1.0, max(1e-6, threshold))
    cumulative = mx.zeros(probabilities[0].shape, dtype=mx.float32)
    halted = mx.zeros(cumulative.shape, dtype=mx.bool_)
    mixed = mx.zeros(states[0].shape, dtype=mx.float32 if fp32_mix else states[0].dtype)
    depth, accumulated = mx.zeros_like(cumulative), []
    for idx, (state, prob) in enumerate(zip(states, probabilities)):
        if idx + 1 < minimum:
            weight = mx.zeros_like(prob)
        elif idx == len(states)-1:
            weight = mx.where(halted, 0.0, 1-cumulative)
        else:
            clipped = mx.clip(prob.astype(mx.float32), 0.0, 1.0)
            new_halt = ~halted & (cumulative+clipped >= target)
            weight = mx.where(~halted, mx.where(new_halt, 1-cumulative, clipped), 0.0)
            halted = halted | new_halt
        weight = mx.maximum(weight, 0)
        cumulative = mx.clip(cumulative+weight, 0.0, 1.0)
        mixed = mixed + state.astype(mixed.dtype) * weight[..., None].astype(mixed.dtype)
        depth = depth + weight*(idx+1)
        accumulated.append(cumulative)
    accumulated[-1] = mx.ones_like(cumulative)
    # Shared recurrent weights require gradients through BOTH endpoints;
    # a detached final state creates an expansion-rewarding semi-gradient.
    mask = None if token_mask is None else token_mask.astype(mx.float32)

    def token_mean(values):
        if mask is None:
            return values.mean()
        if values.ndim == 3:
            values = values.mean(axis=-1)
        return (values * mask).sum() / mx.maximum(mask.sum(), 1.0)

    trajectory = [s.astype(mx.float32) for s in states]
    zero = mx.zeros(())
    distill = (mx.stack([token_mean((s - trajectory[-1])**2) for s in trajectory[:-1]]).mean()
               if len(states) > 1 else zero)
    deltas = [b - a for a, b in zip(trajectory, trajectory[1:])]
    stability = (mx.stack([token_mean((b - a)**2) for a, b in zip(deltas, deltas[1:])]).mean()
                 if len(deltas) > 1 else zero)
    # Relative step norm is a diagnostic; it is not a Lipschitz guarantee.
    def relative(delta, state):
        ms = token_mean(delta**2)
        rms = mx.where(ms > 0, mx.sqrt(mx.maximum(ms, 1e-30)), 0.0)
        return rms / mx.sqrt(mx.maximum(token_mean(state**2), 1e-12))

    contraction = mx.stack([relative(d, s) for d, s in zip(deltas, trajectory)]).mean() if deltas else zero
    return mixed.astype(states[0].dtype), {
        "halting_probs": mx.stack(accumulated, axis=-1), "depth_used": depth,
        "ponder_loss": token_mean(mx.maximum(depth-1, 0)), "distill_loss": distill,
        "stability_loss": stability, "contraction": contraction}
