"""
chronos/mlx/moe.py — MLX-native ChronosMOEFeedForward.

Soft gating is expressed as weighted sum (compile-safe):
    out = avail[i] * expert_out + (1 - avail[i]) * shared_out

No Python branches on mask values, so a compiled training step
(chronos/mlx/training/compiled.py) keeps one graph per signature.
"""
from contextlib import nullcontext

import mlx.core as mx
import mlx.nn as nn

from chronos.mlx.checkpointing import draw, recomputing, recorded, side_output_sink, split_for_backward
from chronos.mlx.moe_kernels import (
    gather_mm_supported, grouped_swiglu, sorted_swiglu, sparse_dispatch_ok, stack_expert_weights, training_availability,
)


def _sparse_ok(dtype) -> bool:
    """Sorted gather_mm dispatch is used only where it passed the one-time
    self-check for this device/dtype (CPU: FP32 only).  Otherwise the exact
    masked-dense path runs: slower, never wrong."""
    return sparse_dispatch_ok(dtype)


class _PageLinear(nn.Linear):
    """A bias-free projection over an existing page, with no random initializer."""

    def __init__(self, weight: mx.array):
        nn.Module.__init__(self)
        self.weight = weight


class FeedForwardMLX(nn.Module):
    """SwiGLU FFN matching ``chronos.model.kernel.FeedForward``."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, page=None):
        super().__init__()
        if page is not None:
            for name, shape in (("gate_proj", (intermediate_size, hidden_size)),
                                ("up_proj", (intermediate_size, hidden_size)),
                                ("down_proj", (hidden_size, intermediate_size))):
                weight = page[name + ".weight"]
                if tuple(weight.shape) != shape:
                    raise ValueError(f"invalid expert page {name}: {weight.shape} != {shape}")
                setattr(self, name, _PageLinear(weight))
            return
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class LazyFeedForwardMLX(nn.Module):
    """Placeholder for an expert whose weights are not resident in MLX memory."""

    def __call__(self, _x: mx.array) -> mx.array:
        raise RuntimeError("MLX lazy expert placeholder executed before materialization")


class ChronosMLXMOE(nn.Module):
    """
    MLX-native Mixture-of-Experts with:
    - LookaheadRouter output stored as last_router_probs
    - Compile-safe soft gating (avail mask → float multiply)
    - Shared expert fallback at zero I/O cost (unified memory)
    """

    def __init__(self, config, *, lazy_experts: bool = False):
        super().__init__()
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        H = config.hidden_size
        I = config.moe_intermediate_size

        self.gate = nn.Linear(H, config.num_experts, bias=False)
        self.experts = [LazyFeedForwardMLX() if lazy_experts else FeedForwardMLX(H, I)
                        for _ in range(config.num_experts)]
        self.shared_experts = [
            FeedForwardMLX(H, I) for _ in range(config.num_shared_experts)
        ]
        object.__setattr__(self, "_last_router_probs", None)  # [B, S, E]
        # One entry per call: a recurrent block dispatches once per iteration.
        object.__setattr__(self, "_iteration_router_probs", [])
        object.__setattr__(self, "_iteration_topk_indices", [])
        # cluster_input_detach: one more record per training dispatch, the gate applied to stop_gradient(x).  Only the
        # cluster-locality term reads it, so that term trains the gate weights and never the hidden states.  The loss
        # reads it inside the (compiled) step, so it is not a compile side output.
        object.__setattr__(self, "cluster_input_detach", bool(getattr(config, "cluster_input_detach", False)))
        object.__setattr__(self, "_iteration_cluster_probs", [])
        # router_scope="shared": later iterations reuse iteration zero's ids.
        object.__setattr__(self, "router_scope", str(getattr(config, "router_scope", "per_iteration") or "per_iteration"))
        object.__setattr__(self, "_shared_topk_idx", None)
        # Per-forward cache of the stacked [E, out, in] expert weights: a
        # recurrent block runs this MoE once per iteration, but its weights
        # only change between optimizer updates.  Opened/closed by the model
        # forward; outside a scope every call stacks fresh (always correct).
        object.__setattr__(self, "_pack_scope", None)
        self.runtime_miss_policy = "sync_on_demand"
        self.runtime_page_limit = None
        self.runtime_peak_batch = 0
        self.fallback_mask_prob = float(getattr(config, "fallback_mask_prob", 0.0) or 0.0)
        # Sorted gather_mm dispatch (requires mlx >= 0.32.4 on M5-class GPUs).
        self.sparse_dispatch = bool(getattr(config, "moe_sparse_dispatch", True)) and gather_mm_supported()
        self.chunk_tokens = int(getattr(config, "moe_chunk_tokens", 0) or 0)
        self.runtime_on_demand_loader = None
        self.runtime_touch_expert = None
        object.__setattr__(self, "runtime_expert_lock", None)

    @property
    def last_router_probs(self):
        return self._last_router_probs

    @property
    def iteration_router_probs(self):
        return self._iteration_router_probs

    @property
    def iteration_topk_indices(self):
        return self._iteration_topk_indices

    @property
    def iteration_cluster_probs(self):
        return self._iteration_cluster_probs

    def accept_side_output(self, kind, value):
        """Record the forward dispatch, including its discrete support."""
        if kind == "indices":
            self._iteration_topk_indices.append(value)
            if self.router_scope == "shared" and self._shared_topk_idx is None:
                object.__setattr__(self, "_shared_topk_idx", value.reshape(-1, value.shape[-1]))
            return
        if kind == "cluster_probs":
            self._iteration_cluster_probs.append(value)
            return
        if kind != "probs":
            raise ValueError(f"unknown MoE side output {kind!r}")
        object.__setattr__(self, "_last_router_probs", value)
        self._iteration_router_probs.append(value)

    def reset_iteration_routing(self):
        object.__setattr__(self, "_iteration_cluster_probs", [])
        object.__setattr__(self, "_iteration_router_probs", [])
        object.__setattr__(self, "_iteration_topk_indices", [])
        object.__setattr__(self, "_shared_topk_idx", None)

    def open_pack_scope(self):
        object.__setattr__(self, "_pack_scope", {})

    def close_pack_scope(self):
        object.__setattr__(self, "_pack_scope", None)

    def _expert_stacks(self):
        scope = self._pack_scope
        if scope is None or recomputing():
            # A recomputation stacks its own primals, so the expert-weight
            # gradients reach the region's inputs.
            return stack_expert_weights(self.experts)
        # Keyed on the live weight arrays, so an expert swapped in mid-forward
        # (lazy promotion) can never be served from a stale stack.
        key = tuple(id(getattr(e, p).weight) for e in self.experts for p in ("gate_proj", "up_proj", "down_proj"))
        hit = scope.get("w")
        if hit is None or hit[0] != key:
            hit = (key, stack_expert_weights(self.experts))
            scope["w"] = hit
        return hit[1]

    @last_router_probs.setter
    def last_router_probs(self, value):
        object.__setattr__(self, "_last_router_probs", value)

    def _grouped_chunked(self, x_flat, topk_idx, topk_weight, fallback):
        """Sparse dispatch over the routed experts, in token chunks when
        ``config.moe_chunk_tokens`` is set and the call is a training forward.

        Each chunk runs under ``mx.checkpoint``: its ``[chunk*K, I]`` gate/up
        activations are recomputed in the backward pass instead of kept for the
        whole row.  Routing, weights and the fallback mask are inputs, so every
        token sees the same experts and the result equals one dispatch (up to
        summation order inside gather_mm)."""
        stacks = self._expert_stacks()
        n = x_flat.shape[0]
        chunk = self.chunk_tokens
        if not self.training or chunk <= 0 or n <= chunk:
            return grouped_swiglu(x_flat, topk_idx, topk_weight, *stacks, fallback=fallback)
        avail, shared = (None, None) if fallback is None else fallback
        outs = []
        prev = None
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            xs = x_flat[start:end]
            if prev is not None:
                xs = mx.depends(xs, prev)   # one chunk's activations live at a time
            if fallback is None:
                def part(xc, ic, wc, g, u, d):
                    return grouped_swiglu(xc, ic, wc, g, u, d)
                prev = mx.checkpoint(part)(xs, topk_idx[start:end], topk_weight[start:end], *stacks)
            else:
                def part(xc, ic, wc, sc, g, u, d):
                    return grouped_swiglu(xc, ic, wc, g, u, d, fallback=(avail, sc))
                prev = mx.checkpoint(part)(xs, topk_idx[start:end], topk_weight[start:end], shared[start:end], *stacks)
            outs.append(prev)
        return mx.concatenate(outs, axis=0)

    def _shared_out(self, x: mx.array) -> mx.array:
        return sum(e(x) for e in self.shared_experts) / len(self.shared_experts)

    def _acquire_expert(self, i: int, python_avail: set):
        """Take a module reference while the store cannot swap it for a placeholder.

        The availability set is a snapshot taken before the forward. A previous
        layer may already have evicted this id. Count a load OR a hit once,
        including when several experts in one dispatch exceed the hot budget.
        """
        with self.runtime_expert_lock or nullcontext():
            expert = self.experts[i]
            if i in python_avail and not isinstance(expert, LazyFeedForwardMLX):
                if self.runtime_touch_expert is not None:
                    self.runtime_touch_expert(int(i))
                return expert
            if self.runtime_miss_policy != "sync_on_demand":
                return None
            loader = self.runtime_on_demand_loader
            if loader is None or not loader(int(i)):
                raise RuntimeError(f"MLX lazy expert {i} could not be loaded on demand")
            expert = self.experts[i]
            if isinstance(expert, LazyFeedForwardMLX):
                raise RuntimeError(f"MLX lazy expert {i} was selected but not materialized")
            return expert

    def _stream_grouped(self, x, idx, weight, selected, counts, available, limit):
        """Bound the temporary expert stack even when a prompt touches all pages.

        The page store can evict a module while its weights are still referenced
        by a deferred computation. Complete each chunk before acquiring the next.
        Preserve slot order for the final BF16 reduction, even if limit < top-k.
        """
        n, k = idx.shape
        h = x.shape[-1]
        flat = idx.reshape(-1)
        order = mx.argsort(flat)
        ids = flat[order]
        rows = x[order // k].reshape(-1, 1, h)
        outputs = []
        start = 0
        for offset in range(0, len(selected), limit):
            group = selected[offset:offset + limit]
            stop = start + sum(counts[eid] for eid in group)
            remap = [0] * self.num_experts
            for local, eid in enumerate(group):
                remap[eid] = local
            indices = mx.array(remap, dtype=mx.int32)[ids[start:stop]]
            experts = [self._acquire_expert(eid, available) for eid in group]
            self.runtime_peak_batch = max(self.runtime_peak_batch, len(experts))
            out = sorted_swiglu(rows[start:stop], indices, *stack_expert_weights(experts))
            mx.eval(out)
            outputs.append(out)
            del experts
            start = stop
        slots = mx.concatenate(outputs, axis=0)[mx.argsort(order)].reshape(n, k, h)
        return (slots * weight[..., None].astype(slots.dtype)).sum(axis=1)

    def _lazy_grouped(self, x_flat, topk_idx, topk_weight, counts, python_avail, shared_out):
        """Lazy/offload MoE through ``grouped_swiglu`` over the live experts only.

        The full-memory path runs the same kernel, so a lazy decode reproduces
        the full decode instead of re-rounding through the per-expert loop
        (bf16 on the GPU: a different summation order flips near-tied greedy
        tokens).  Routed ids are remapped into a compact stack of the live
        experts; a miss maps to a spare slot whose output the shared expert
        replaces (the loop path's fallback)."""
        selected = [i for i, count in enumerate(counts) if count]
        limit = self.runtime_page_limit or self.num_experts
        if len(selected) > limit and self.runtime_miss_policy == "sync_on_demand":
            return shared_out + self._stream_grouped(
                x_flat, topk_idx, topk_weight, selected, counts, python_avail, limit)
        live, experts = [], []
        for i in selected:
            expert = self._acquire_expert(i, python_avail)
            if expert is not None:
                # Take the module now: loading the next selected expert may
                # evict this one from the hot set (its weights stay valid).
                live.append(i)
                experts.append(expert)
        self.runtime_peak_batch = max(self.runtime_peak_batch, len(experts))
        if not live:
            # Every routed slot missed: each is served by the shared output.
            return shared_out + shared_out * topk_weight.sum(axis=-1, keepdims=True).astype(shared_out.dtype)
        remap = [len(live)] * self.num_experts
        for j, i in enumerate(live):
            remap[i] = j
        fallback = None
        if len(live) < len(selected):
            experts.append(experts[0])                     # spare slot; its output is replaced
            fallback = (mx.arange(len(experts)) < len(live), shared_out)
        local = mx.array(remap, dtype=mx.int32)[topk_idx]
        routed = grouped_swiglu(x_flat, local, topk_weight, *stack_expert_weights(experts), fallback=fallback)
        return routed + shared_out

    def __call__(
        self,
        x: mx.array,
        available_expert_mask: mx.array = None,
        top_k: int | None = None,
    ) -> mx.array:
        """
        x: [B, S, H]
        available_expert_mask: [num_experts] float (1.0 = in GPU, 0.0 = miss)
                                or None for training (all available).
        """
        B, S, H = x.shape
        x_flat = x.reshape(-1, H)                        # [N, H]

        gate_input, shared_input, expert_input = split_for_backward(x_flat, self.training, 3)
        cluster_weight = None
        if (self.training and self.cluster_input_detach and type(self.gate) is nn.Linear
                and self.gate.weight.dtype in (mx.bfloat16, mx.float16)):
            # Combine task and gate-only gradients within this dispatch,
            # before adding the contributions of other loop iterations.
            gate_weight, cluster_weight = split_for_backward(self.gate.weight, True)
            logits = gate_input @ gate_weight.T
        else:
            logits = self.gate(gate_input)
        scores = mx.softmax(logits.astype(mx.float32), axis=-1)  # [N, E]
        probs = scores.reshape(B, S, self.num_experts)
        # Inside a recomputed block (``chronos.mlx.checkpointing``) side
        # outputs leave the region as region outputs; the loss then reads the
        # forward-pass arrays and never a recomputed copy.
        sink = side_output_sink()

        # top-k routing (router_scope="shared": later iterations reuse the
        # first dispatch's ids).  Indices are discrete: gradients flow through
        # topk_weight (gathered scores) only.  ``recorded`` makes a
        # recomputation follow the forward pass's routing exactly.
        # Graded top-k: a later loop iteration may route to fewer experts (top_k < num_experts_per_tok).
        k = self.num_experts_per_tok if not top_k else max(1, min(int(top_k), self.num_experts_per_tok))
        shared_idx = recorded(lambda: self._shared_topk_idx if self.router_scope == "shared" else None)
        if shared_idx is not None and shared_idx.shape[0] == scores.shape[0]:
            topk_idx = shared_idx
            if k < shared_idx.shape[1]:
                # Keep the k best-scoring experts of the first dispatch (no new expert is touched).
                topk_idx = recorded(lambda: mx.stop_gradient(mx.take_along_axis(
                        shared_idx,
                        mx.argpartition(-mx.take_along_axis(scores, shared_idx, axis=-1), kth=k - 1, axis=-1)[:, :k],
                        axis=-1)))
        else:
            topk_idx = recorded(lambda: mx.stop_gradient(mx.argpartition(-scores, kth=k - 1, axis=-1)[:, :k]))
        indices = mx.stop_gradient(topk_idx.reshape(B, S, -1))
        if sink is not None:
            sink.append((self, "indices", indices))
            sink.append((self, "probs", probs))
        else:
            self.accept_side_output("indices", indices)
            self.accept_side_output("probs", probs)
        if self.cluster_input_detach and self.training:
            detached = mx.stop_gradient(x_flat)
            cluster_logits = self.gate(detached) if cluster_weight is None else detached @ cluster_weight.T
            cprobs = mx.softmax(cluster_logits.astype(mx.float32), axis=-1).reshape(B, S, self.num_experts)
            if sink is not None:
                sink.append((self, "cluster_probs", cprobs))
            else:
                self.accept_side_output("cluster_probs", cprobs)
        topk_weight = mx.take_along_axis(scores, topk_idx, axis=-1)   # [N, K]
        if self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(axis=-1, keepdims=True) + 1e-20)

        y = mx.zeros_like(x_flat)

        if available_expert_mask is None and self.sparse_dispatch and _sparse_ok(x_flat.dtype) and not any(
            isinstance(e, LazyFeedForwardMLX) for e in self.experts
        ):
            # Sparse dispatch: each token runs only its top-k experts.
            shared = self._shared_out(shared_input) if len(self.shared_experts) > 0 else None
            fallback = None
            if self.training and self.fallback_mask_prob > 0.0 and shared is not None:
                # Cache-miss simulation (PyTorch parity): an unavailable routed
                # expert is served by the shared expert, as at offload inference.
                fallback = (draw(lambda: training_availability(self.num_experts, self.fallback_mask_prob)), shared)
            y = self._grouped_chunked(expert_input, topk_idx, topk_weight, fallback)
            if shared is not None:
                y = y + shared
        elif available_expert_mask is None:
            # Dense reference uses the same availability draw as sparse
            # dispatch, including when the device self-check disables gather_mm.
            shared = self._shared_out(shared_input) if self.shared_experts else None
            available = None
            if self.training and self.fallback_mask_prob > 0.0 and shared is not None:
                available = draw(lambda: training_availability(self.num_experts, self.fallback_mask_prob))
            for i, expert in enumerate(self.experts):
                w = mx.where(topk_idx == i, topk_weight, 0.0).sum(axis=-1, keepdims=True)
                result = expert(expert_input)
                if available is not None:
                    result = mx.where(available[i], result, shared)
                y = y + result * w.astype(x_flat.dtype)
            if shared is not None:
                y = y + shared
        else:
            # Inference: compile-safe soft gating
            python_avail = None
            if isinstance(available_expert_mask, (set, list, tuple)):
                python_avail = set(int(v) for v in available_expert_mask)
                avail = None
            else:
                avail = available_expert_mask.astype(x_flat.dtype)  # [E] float
            shared_out = self._shared_out(x_flat) if self.shared_experts else mx.zeros_like(x_flat)
            selected_host = None
            if python_avail is not None:
                # One host read for every expert's selection (was one
                # ``.item()`` sync per expert per MoE call during decode).
                counts = mx.zeros((self.num_experts,), dtype=mx.int32).at[topk_idx.reshape(-1)].add(1).tolist()
                selected_host = [count > 0 for count in counts]
                # Read by residency planners from the runtime hooks below.
                object.__setattr__(self, "_selected_host", selected_host)
                if self.sparse_dispatch and len(self.shared_experts) > 0 and _sparse_ok(x_flat.dtype):
                    y = self._lazy_grouped(x_flat, topk_idx, topk_weight, counts, python_avail, shared_out)
                    return y.reshape(B, S, H)

            for i, expert in enumerate(self.experts):
                sel = (topk_idx == i)
                tok_mask = sel.any(axis=-1)
                w = mx.where(sel, topk_weight, 0.0).sum(axis=-1, keepdims=True)

                if python_avail is not None:
                    selected = bool(selected_host[i])
                    if not selected:
                        continue
                    live = self._acquire_expert(i, python_avail)
                    blended = live(x_flat) if live is not None else shared_out
                else:
                    if isinstance(expert, LazyFeedForwardMLX):
                        raise RuntimeError(
                            "MLX lazy expert placeholder received a tensor mask. "
                            "Use Python set masks for lazy/offload inference so "
                            "selected experts can be materialized before execution."
                        )
                    expert_out  = expert(x_flat)
                    # avail[i]==1 → expert; avail[i]==0 → shared fallback
                    blended = avail[i] * expert_out + (1.0 - avail[i]) * shared_out
                contrib = blended * w * tok_mask[:, None]
                y = y + contrib
                if python_avail is not None and self.runtime_page_limit:
                    self.runtime_peak_batch = max(self.runtime_peak_batch, 1)
                    mx.eval(y)
                    del live
            if len(self.shared_experts) > 0:
                y = y + shared_out

        return y.reshape(B, S, H)
