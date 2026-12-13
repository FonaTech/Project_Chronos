"""Optimizer update boundaries shared by the Torch training stages."""
from __future__ import annotations

from contextlib import contextmanager
import math
import torch

from chronos.model.temporal_loss import real_token_mask_torch
from chronos.trainer.device_utils import optimizer_step_with_scaler
from chronos.trainer.optim_utils import apply_lr, get_lr


@contextmanager
def supervised_forward(trainer, step: int, total_steps: int):
    """Keep schedule, depth bucket and routing budget fixed across an update."""
    accum = max(1, int(trainer.args.accumulation_steps))
    update, total = math.ceil(step / accum), math.ceil(total_steps / accum)
    apply_lr(trainer.optimizer, get_lr(update, total, trainer.args.learning_rate))
    controller = getattr(getattr(trainer.model, "model", None), "recurrent_controller", None)
    if controller is None:
        yield
        return
    controller.set_training_progress(update, total)
    previous = getattr(controller, "_step_depth", None)
    if not getattr(trainer, "_pending_micro", 0):
        trainer._update_depth = controller.execution_depth(trainer.config, True)
    controller._step_depth = trainer._update_depth
    try:
        yield
    finally:
        controller._step_depth = previous


def supervised_backward(trainer, loss, labels, step: int, total_steps: int):
    """Weigh each mean by its number of next-token targets."""
    update_backward(trainer, loss, labels[:, 1:].ne(-100).sum(), labels[:, 1:].numel(),
                    real_token_mask_torch(labels) if trainer.paged_training.enabled else None, step, total_steps)


def update_backward(trainer, loss, n, capacity: int, token_mask, step: int, total_steps: int):
    """Weight means by their denominators (tokens, pairs or groups), then clip once.

    Use a fixed reference size to keep the scaled losses near unity in FP16.
    Correct the denominator on the FP32 gradients, including partial last steps.
    """
    accum = max(1, int(trainer.args.accumulation_steps))
    if not getattr(trainer, "_pending_micro", 0):
        trainer._reference_tokens = max(1, capacity * accum)
        trainer._pending_tokens = 0
    if isinstance(n, int):
        n = loss.new_tensor(n, dtype=torch.long)
    weight = n.float() / trainer._reference_tokens
    trainer.scaler.scale(loss.float() * weight).backward()
    trainer._pending_tokens += n
    trainer._pending_micro = getattr(trainer, "_pending_micro", 0) + 1
    commit = trainer._pending_micro >= accum or (total_steps > 0 and step >= total_steps)
    if trainer.paged_training.enabled:
        trainer.paged_training.observe(token_mask=token_mask, commit=commit)
    if not commit:
        return
    actual = int(trainer._pending_tokens.item())
    trainer._pending_micro = 0
    if not actual:
        trainer.optimizer.zero_grad(set_to_none=True)
        raise ValueError("optimizer step contains no supervised tokens")
    optimizer_step_with_scaler(trainer.scaler, trainer.optimizer, trainer.model.parameters(),
                               trainer.args.grad_clip, grad_multiplier=trainer._reference_tokens / actual)
