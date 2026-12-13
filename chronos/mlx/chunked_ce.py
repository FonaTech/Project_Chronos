"""Chunked cross-entropy for MLX: the LM-head loss without ``[B, S, V]`` logits.

For long contexts the FP32 logits dominate peak memory (S=65536, V=16384:
4 GiB per row).  The reference path checkpoints each chunk.  During
training the first-order path computes softmax minus one-hot while the
logits are live, retaining hidden and head gradients for the scalar VJP.
Both paths accumulate the head gradient in FP32 across chunks.

The value equals the mean cross-entropy over labels that are not
``ignore_index``, in FP32, as the full path with ``logits_dtype=mx.float32``.
"""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

DEFAULT_CHUNK = 4096


def _chunk_sum(h, w, lab, keep):
    """Summed CE of one chunk: rows ``h [n, H]``, head ``w [V, H]``, FP32."""
    logits = h.astype(mx.float32) @ w.astype(mx.float32).T
    losses = nn.losses.cross_entropy(logits, mx.stop_gradient(lab), reduction="none")
    return (losses * mx.stop_gradient(keep)).sum()


_chunk_sum_ckpt = mx.checkpoint(_chunk_sum)


@lru_cache(maxsize=32)
def _training_sum(chunk):
    @mx.custom_function
    def compute(h, w, lab, keep):
        # The VJP receives one scalar multiplier (loss reduction, mixed
        # precision scaling or task weight). Apply it before casting, not
        # separately to each low-precision partial sum.
        head = w.astype(mx.float32)
        dw = mx.zeros_like(head)
        total = mx.zeros((), dtype=mx.float32)
        dh = []
        for start in range(0, h.shape[0], chunk):
            end = min(start + chunk, h.shape[0])
            rows = h[start:end].astype(mx.float32)
            if dh:
                rows = mx.depends(rows, [total, dh[-1], dw])
            logits = rows @ head.T
            target, active = lab[start:end], keep[start:end]
            # Native row loss centers logits before computing the normalizer.
            # Subtracting the selected logit after a large logsumexp loses it.
            losses = nn.losses.cross_entropy(logits, target, reduction="none")
            total = total + (losses * active).sum()
            # Stable softmax avoids cancellation from exp(logits - logsumexp)
            # when all logits have a large common offset.
            err = mx.softmax(logits, axis=-1).at[mx.arange(target.size), target].add(-1.)
            err = err * active[:, None]
            dh.append(err @ head)
            dw = dw + err.T @ rows
        return total, mx.concatenate(dh, axis=0), dw

    @compute.vjp
    def backward(inputs, cotangents, outputs):
        h, w, lab, keep = inputs
        scale = cotangents[0].astype(mx.float32)
        return ((outputs[1] * scale).astype(h.dtype), (outputs[2] * scale).astype(w.dtype),
                mx.zeros_like(lab), mx.zeros_like(keep))

    return compute


def fused_chunked_ce(hidden, weight, labels, ignore_index=-100, chunk=DEFAULT_CHUNK):
    """First-order scalar training loss. Use chunked_lm_loss for higher derivatives."""
    h = hidden.reshape(-1, hidden.shape[-1])
    lb = labels.reshape(-1)
    if h.shape[0] != lb.size:
        raise ValueError("one target is required per hidden row")
    if not lb.size:
        return h.astype(mx.float32).sum() * 0
    keep = mx.stop_gradient((lb != ignore_index).astype(mx.float32))
    safe = mx.stop_gradient(mx.where(lb != ignore_index, lb, 0).astype(mx.int32))
    total = _training_sum(max(1, int(chunk)))(h, weight, safe, keep)[0]
    return total / mx.maximum(keep.sum(), 1.0)


def chunked_ce_sum(hidden, weight, labels, ignore_index=-100, chunk=DEFAULT_CHUNK):
    """``(sum of CE, number of supervised labels)`` over ``hidden [..., H]`` / ``labels [...]``."""
    H = hidden.shape[-1]
    h = hidden.reshape(-1, H)
    lb = labels.reshape(-1)
    keep = (lb != ignore_index).astype(mx.float32)
    safe = mx.where(lb != ignore_index, lb, 0).astype(mx.int32)
    n = h.shape[0]
    step = max(1, int(chunk))
    head = weight.astype(mx.float32)
    total = mx.zeros((), dtype=mx.float32)
    for start in range(0, n, step):
        end = min(n, start + step)
        rows = h[start:end]
        if start:
            # Serialize the chunks: chunk k+1 starts after chunk k's sum exists,
            # so the scheduler never holds several chunks' logits at once.
            rows = mx.depends(rows, total)
        total = total + _chunk_sum_ckpt(rows, head, safe[start:end], keep[start:end])
    return total, keep.sum()


def chunked_lm_loss(hidden, weight, labels, ignore_index=-100, chunk=DEFAULT_CHUNK):
    """Mean CE of labels aligned with ``hidden`` (no shift), chunked."""
    total, count = chunked_ce_sum(hidden, weight, labels, ignore_index, chunk)
    return total / mx.maximum(count, 1.0)


def chunked_shifted_lm_loss(hidden, weight, labels, ignore_index=-100, chunk=DEFAULT_CHUNK):
    """Mean CE where position t predicts ``labels[:, t + 1]`` (the causal shift)."""
    return chunked_lm_loss(hidden[:, :-1, :], weight, labels[:, 1:], ignore_index, chunk)


def ce_chunk_for(config, seq_rows: int) -> int:
    """Rows per CE chunk from ``config.ce_chunk_size``; 0 = no chunking (full logits)."""
    size = int(getattr(config, "ce_chunk_size", 0) or 0)
    return 0 if size <= 0 or size >= int(seq_rows) else size
