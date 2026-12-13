"""
chronos/trainer/loss_mixin.py

Reusable loss-mixing helpers shared across all Chronos training stages
(pretrain, SFT, DPO, ORPO, GRPO). Centralizing this keeps each stage
trainer thin and guarantees lookahead supervision is preserved through
the whole 6-stage chain rather than being silently dropped by a stage
that forgot to add it.

Two helpers are exposed:

- ``chronos_loss_term(model, base_loss, lookahead_probs, config)`` —
  appends λ_balance·L_aux + λ_temporal·L_temporal + λ_lookahead·L_lookahead
  to any base loss (CE for pretrain/SFT, DPO loss, ORPO loss, etc.).

- ``router_kl_anchor(current_router_probs, ref_router_probs, lambda_anchor)`` —
  KL(current || reference) penalty. Captured at the start of an alignment
  stage by running the freshly-loaded model in eval mode on a calibration
  batch; prevents the alignment gradients from drifting routing away from
  the pretrained distribution that the cluster layout was optimized for.
"""
from __future__ import annotations

from typing import List, Optional

import torch

from chronos.model.moe_chronos import ChronosMOEFeedForward
from chronos.model.temporal_loss import (
    cluster_locality_loss,
    dispatch_mass,
    iteration_cluster_spread,
    temporal_locality_loss,
    lookahead_supervision_loss,
    lookahead_topk_hit_loss,
    lookahead_union_loss,
    real_token_mask_torch,
    router_locality_loss,
    router_offload_metrics,
    segment_cluster_loss,
)


def collect_router_probs(model, *, with_grad: bool = False) -> Optional[torch.Tensor]:
    """Stack router probs from every ChronosMOEFeedForward layer.

    Args:
        with_grad: when True, returns the live tensor that still has an
                   autograd edge back to the gate (used by training loss
                   terms that need to shape the gate). When False, returns
                   the detached tensor (safe for logging / cluster layout
                   / KL anchor reference / lookahead teacher).

    Returns: ``[B, S, L, E]`` or ``None`` if no MoE layers fired in the
    last forward pass (e.g. before the first forward).
    """
    probs: List[torch.Tensor] = []
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, ChronosMOEFeedForward):
            p = mlp.last_router_probs_grad if with_grad else mlp.last_router_probs
            if p is not None:
                probs.append(p)
    if not probs:
        return None
    return torch.stack(probs, dim=2)


def cluster_membership_tensor(config, device=None) -> torch.Tensor:
    """``[E, C]`` one-hot of ``chronos.expert_clusters.training_clusters(config)``."""
    from chronos.expert_clusters import cluster_membership, training_clusters
    e = int(config.num_experts)
    return torch.tensor(cluster_membership(training_clusters(config), e), dtype=torch.float32, device=device)


def collect_iteration_router_probs(model, *, with_grad: bool = False) -> Optional[torch.Tensor]:
    """Every dispatch decision of the last forward as ``[B, S, V, E]``.

    A recurrent block routes once per loop iteration, so V counts virtual
    layers (prelude + groups·depth + coda for a full-depth forward).  Load
    balance and temporal locality must hold for each of them.
    """
    probs: List[torch.Tensor] = []
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, ChronosMOEFeedForward):
            probs.extend(mlp.iteration_router_probs_grad if with_grad else mlp.iteration_router_probs)
    if not probs:
        return None
    return torch.stack(probs, dim=2)


def page_budget_loss(scores, ids, budget, history, mask=None, documents=None):
    """Align first dispatches to a small union of physical page ids.

    Each layer votes once per selected id. Mean confidence breaks ties and
    the last token in the same document supplies an optional prior. The
    discrete set is detached. Penalize a layer only when its strongest
    outside expert is within 0.1 log units of its kth inside expert.
    """
    scores = scores.float()
    e, k = scores.size(-1), ids.size(-1)
    budget = budget or min(e, 2 * k)
    if budget >= e:
        return scores.sum() * 0
    with torch.no_grad():
        votes = torch.zeros_like(scores).scatter_(-1, ids.long(), 1.).sum(dim=2)
        rank = votes + .5 * scores.mean(dim=2)
        if history and rank.size(1) > 1:
            last = rank[:, :-1]
            if mask is not None:
                last = last * (mask[:, :-1] * mask[:, 1:])[..., None]
            if documents is not None:
                last = last * documents[:, :-1].eq(documents[:, 1:])[..., None]
            rank = rank + history * torch.cat((torch.zeros_like(rank[:, :1]), last), dim=1)
        chosen = rank.topk(budget, dim=-1).indices
        hot = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, chosen, True).unsqueeze(2)
        kth = scores.masked_fill(~hot, -1.).topk(k, dim=-1).indices[..., -1:]
    floor = scores.gather(-1, kth).squeeze(-1)
    outside = scores.masked_fill(hot, -1.).amax(dim=-1)
    gap = outside.clamp_min(1e-12).log() - floor.clamp_min(1e-12).log() + .1
    loss = torch.relu(gap).mean(dim=2)
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.float().sum().clamp_min(1)


def current_route_loss(model, prediction, config, mask):
    """Predict physical page requests from the sampled token, before the prelude.

    Each physical layer contributes equally. Prelude and coda share the nearest
    recurrent head. Use executed ids so ties and restricted routes are exact.
    """
    current = prediction[:, :, 0].float()
    losses = []
    for layer_id, layer in enumerate(model.model.layers):
        indices = getattr(getattr(layer, "mlp", None), "iteration_topk_indices", ())
        if not indices:
            continue
        head = current
        if current.ndim == 4:
            group = max(0, min(layer_id - config.prelude_layers, current.size(2) - 1))
            head = current[:, :, group]
        p = head.gather(-1, indices[0].long())
        losses.append(-p.clamp_min(1e-9).log().mean(-1))
    if not losses:
        return current.sum() * 0
    loss = torch.stack(losses).mean(0)
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.float().sum().clamp_min(1)


def collect_dispatch_mask(model, router_4d: torch.Tensor) -> Optional[torch.Tensor]:
    """Actual selected experts in the same virtual-layer order as router_4d.

    Top-k of the current softmax need not be the executed route. Shared
    routing can only re-score the first set and later steps can reduce k.
    """
    ids = [
        index for layer in model.model.layers
        for index in getattr(getattr(layer, "mlp", None), "iteration_topk_indices", ())
    ]
    if not ids:  # External models may supply only probabilities.
        return None
    if len(ids) != router_4d.size(2):
        raise ValueError("route ids and router probabilities describe different dispatches")
    selected = torch.zeros_like(router_4d, dtype=torch.bool)
    for group, idx in enumerate(ids):
        selected[:, :, group].scatter_(-1, idx, True)
    return selected


def cluster_source_probs(model, config, router_4d: torch.Tensor, *, selected=None) -> torch.Tensor:
    """The ``[B, S, V, E]`` probabilities the cluster term reads (MLX twin: ``_cluster_objective``).  With
    ``cluster_input_detach`` they are the gate applied to ``x.detach()`` (the term trains the gate weights only);
    ``cluster_locality_mass="dispatch"`` keeps each dispatch's top-k experts, renormalized."""
    source = router_4d
    if bool(getattr(config, "cluster_input_detach", False)):
        probs: List[torch.Tensor] = []
        for layer in model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, ChronosMOEFeedForward):
                probs.extend(getattr(mlp, "iteration_cluster_probs_grad", None) or [])
        if probs:
            stacked = torch.stack(probs, dim=2)
            if stacked.shape == router_4d.shape:
                source = stacked
    if str(getattr(config, "cluster_locality_mass", "soft") or "soft") == "dispatch":
        if selected is None:
            selected = collect_dispatch_mask(model, router_4d)
        if selected is None:
            return dispatch_mass(source.float(), int(getattr(config, "num_experts_per_tok", 1) or 1))
        mass = source.float() * selected
        source = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return source


def first_iteration_router_probs(model) -> Optional[torch.Tensor]:
    """Step-0 routing per physical layer (lookahead teacher; prefetch key)."""
    probs = []
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, ChronosMOEFeedForward) and mlp.iteration_router_probs:
            probs.append(mlp.iteration_router_probs[0])
    return torch.stack(probs, dim=2) if probs else None


def recurrent_iteration_probs(model, config, *, with_grad: bool = True) -> Optional[torch.Tensor]:
    """``[B, S, G, D, E]``: router probabilities of each recurrent layer at each loop iteration (None unless
    every recurrent layer dispatched the same number, at least 2, of times in the last forward)."""
    start, groups = int(getattr(config, "prelude_layers", 0) or 0), int(getattr(config, "recurrent_groups", 0) or 0)
    rows = []
    for layer in list(model.model.layers)[start:start + groups]:
        mlp = getattr(layer, "mlp", None)
        if not isinstance(mlp, ChronosMOEFeedForward):
            return None
        seq = mlp.iteration_router_probs_grad if with_grad else mlp.iteration_router_probs
        if not seq:
            return None
        rows.append(torch.stack(list(seq), dim=2))
    if not rows or rows[0].shape[2] < 2 or any(r.shape[2] != rows[0].shape[2] for r in rows):
        return None
    return torch.stack(rows, dim=2)


def iteration_mean_router_probs(model) -> Optional[torch.Tensor]:
    """Per physical layer, router probabilities averaged over its loop iterations ``[B, S, L, E]``
    (lookahead teacher covering every iteration; the step-0 routing for one-dispatch layers)."""
    probs = []
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, ChronosMOEFeedForward) and mlp.iteration_router_probs:
            probs.append(torch.stack(list(mlp.iteration_router_probs), dim=0).mean(dim=0))
    return torch.stack(probs, dim=2) if probs else None


def lookahead_teacher(router_4d, lookahead_probs, config):
    """Align prediction head g to physical layer prelude_layers + g."""
    if lookahead_probs.dim() == 4:
        return router_4d.mean(dim=2).detach()
    groups = lookahead_probs.shape[3]
    start = int(getattr(config, "prelude_layers", 0))
    teacher = router_4d[:, :, start:start + groups, :]
    if teacher.shape[2] != groups:
        raise ValueError("lookahead heads do not match the recurrent physical layers")
    return teacher.detach()


def chronos_loss_term(
    model,
    base_loss: torch.Tensor,
    lookahead_probs: Optional[torch.Tensor],
    config,
    *,
    aux_loss: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    token_mask: Optional[torch.Tensor] = None,
    router_ref: Optional[torch.Tensor] = None,
    metrics: Optional[dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Combine `base_loss` with the Chronos-specific regularizers:

        L = L_base
            + λ_balance  · L_aux            (if aux_loss provided)
            + λ_temporal · L_temporal       (if seq has ≥2 tokens)
            + λ_lookahead · L_lookahead     (if lookahead_probs + λ_la > 0)

    The function is safe to call from any stage: it gracefully degrades
    when the necessary tensors are unavailable (e.g. lookahead_probs is
    None during a model that doesn't expose it).

    ``input_ids`` (and ``labels``, for the padding mask) let
    ``cluster_locality_mode="segment"`` find the documents of the batch;
    without them the window form is used.
    """
    loss = base_loss

    router_4d = collect_iteration_router_probs(model, with_grad=True)
    mask = token_mask
    if mask is None and labels is not None:
        mask = real_token_mask_torch(labels)
    lambda_balance = float(getattr(config, "lambda_balance", 0.0))
    selected = None
    if lambda_balance > 0 and aux_loss is not None:
        if router_4d is None:
            loss = loss + lambda_balance * aux_loss
        else:
            # Match MLX's sum over virtual layers and exclude padding. The
            # zero edge retains the dead-expert bookkeeping of the MoE block.
            b, s, _, experts = router_4d.shape
            k = max(1, min(int(config.num_experts_per_tok), experts))
            weights = router_4d.new_ones(b, s) if mask is None else mask.float()
            weights = weights / weights.sum().clamp_min(1)
            selected = collect_dispatch_mask(model, router_4d)
            if selected is None:
                indices = router_4d.detach().topk(k, sorted=False).indices
                selected = torch.zeros_like(router_4d, dtype=torch.bool).scatter_(-1, indices, True)
            load = (selected * weights[..., None, None]).sum(dim=(0, 1))
            importance = (router_4d * weights[..., None, None]).sum(dim=(0, 1))
            loss = loss + lambda_balance * ((load * importance).sum() * experts + 0 * aux_loss)

    if router_4d is not None and router_4d.shape[1] > 0:
        router_mean = router_4d.mean(dim=2)
        lam = float(getattr(config, "lambda_router_anchor", 0.0))
        if router_ref is not None and lam > 0:
            # Use the live virtual-layer mean. The detached probabilities
            # kept for telemetry would give an anchor with zero gradient.
            b = min(router_mean.shape[0], router_ref.shape[0])
            s = min(router_mean.shape[1], router_ref.shape[1])
            anchor = router_kl_anchor(router_mean[:b, :s], router_ref[:b, :s], lam, mask)
            loss = loss + anchor
            if metrics is not None:
                metrics["anchor"] = anchor.detach()
        reset = bool(getattr(config, "reset_router_at_documents", False))
        reset_look = getattr(config, "reset_lookahead_at_documents", None)
        reset_look = reset if reset_look is None else reset_look
        docs = None
        if input_ids is not None and (reset or reset_look):
            from chronos.expert_clusters import SEGMENT_BOUNDARY_ID
            boundary = input_ids.eq(SEGMENT_BOUNDARY_ID).long()
            docs = boundary.cumsum(dim=1) - boundary
        router_docs = docs if reset else None
        look_docs = docs if reset_look else None
        page_weight = float(getattr(config, "lambda_page_budget", 0.0))
        if page_weight:
            moes = [layer.mlp for layer in model.model.layers
                    if getattr(getattr(layer, "mlp", None), "iteration_topk_indices", ())]
            if moes:
                scores = torch.stack([(m.iteration_cluster_probs_grad or m.iteration_router_probs_grad)[0]
                                      for m in moes], dim=2)
                ids = torch.stack([m.iteration_topk_indices[0] for m in moes], dim=2)
                page_loss = page_budget_loss(scores, ids, config.page_budget_experts, config.page_budget_history,
                                             mask, router_docs)
                loss = loss + page_weight * page_loss
                if metrics is not None:
                    metrics["page_budget"] = page_loss.detach()
        lambda_temporal = float(getattr(config, "lambda_temporal", 0.0))
        if lambda_temporal > 0.0 and router_mean.shape[1] > 1:
            loss = loss + lambda_temporal * temporal_locality_loss(
                router_mean, mask, router_docs, getattr(config, "temporal_grad_span", 0))
        lambda_router_locality = float(getattr(config, "lambda_router_locality", 0.0))
        if lambda_router_locality > 0.0:
            loss = loss + lambda_router_locality * router_locality_loss(
                router_mean, int(getattr(config, "num_experts_per_tok", 1) or 1), mask, router_docs,
            )
        lambda_cluster = float(getattr(config, "lambda_cluster_locality", 0.0) or 0.0)
        if lambda_cluster > 0.0:
            from chronos.expert_clusters import cluster_budget, cluster_locality_mode, segment_ids
            membership = cluster_membership_tensor(config, router_4d.device)
            window = int(getattr(config, "cluster_locality_window", 0) or 0)
            source = cluster_source_probs(model, config, router_4d, selected=selected)
            budget = cluster_budget(config)
            if cluster_locality_mode(config) == "segment" and input_ids is not None:
                ids = input_ids.detach().cpu().numpy()
                cluster_term = segment_cluster_loss(source, membership, segment_ids(ids, window), mask, budget=budget)
            else:
                cluster_term = cluster_locality_loss(source, membership, window, budget=budget, token_mask=mask)
            loss = loss + lambda_cluster * cluster_term

        lambda_iteration = float(getattr(config, "lambda_iteration_cluster", 0.0) or 0.0)
        if lambda_iteration > 0.0:
            iteration_probs = recurrent_iteration_probs(model, config)
            if iteration_probs is not None:
                loss = loss + lambda_iteration * iteration_cluster_spread(iteration_probs, cluster_membership_tensor(config, iteration_probs.device), mask)

        current_weight = float(getattr(config, "lambda_lookahead_current", 0.0))
        if current_weight and lookahead_probs is not None:
            current_loss = current_route_loss(model, lookahead_probs, config, mask)
            loss = loss + current_weight * current_loss
            if metrics is not None:
                metrics["lookahead_current"] = current_loss.detach()
        lambda_lookahead = float(getattr(config, "lambda_lookahead", 0.0))
        lookahead_steps = int(getattr(config, "lookahead_steps", 0))
        if (
            lookahead_probs is not None
            and lambda_lookahead > 0.0
            and lookahead_steps > 0
        ):
            # Teacher must be detached: lookahead targets are stop-grad'd
            # by construction (we predict the *future* router state).
            source = (iteration_mean_router_probs(model) if getattr(config, "lookahead_teacher_scope", "first") == "iterations"
                    else first_iteration_router_probs(model))
            teacher = lookahead_teacher(source, lookahead_probs, config)
            la = lookahead_supervision_loss(lookahead_probs, teacher, lookahead_steps, mask, look_docs)
            if metrics is not None:
                metrics["lookahead"] = la.detach()
            loss = loss + lambda_lookahead * la
            lambda_lookahead_topk = float(getattr(config, "lambda_lookahead_topk", 0.0))
            if lambda_lookahead_topk > 0.0:
                topk_loss = lookahead_topk_hit_loss(
                    lookahead_probs,
                    teacher,
                    lookahead_steps,
                    int(getattr(config, "num_experts_per_tok", 1) or 1), mask, look_docs,
                )
                loss = loss + lambda_lookahead_topk * topk_loss
            lambda_lookahead_union = float(getattr(config, "lambda_lookahead_union", 0.0))
            if lambda_lookahead_union > 0.0:
                union_loss = lookahead_union_loss(
                    lookahead_probs,
                    teacher,
                    lookahead_steps,
                    int(getattr(config, "num_experts_per_tok", 1) or 1), mask, look_docs,
                )
                loss = loss + lambda_lookahead_union * union_loss
    # Recurrent-depth regularizers are exposed by ChronosModel without
    # changing the HuggingFace output tuple.  This keeps all six stage
    # trainers source-compatible while shaping the shared transition.
    recurrent_state = getattr(getattr(model, "model", None), "last_recurrent_state", None)
    if recurrent_state:
        ponder_coef = float(getattr(config, "ponder_loss_coef", 0.0))
        stability_coef = float(getattr(config, "recurrent_stability_coef", 0.0))
        distill_coef = float(getattr(config, "recurrent_distill_coef", 0.0))
        if ponder_coef > 0:
            loss = loss + ponder_coef * recurrent_state["ponder_loss"]
        if stability_coef > 0:
            loss = loss + stability_coef * recurrent_state["stability_loss"]
        if distill_coef > 0:
            loss = loss + distill_coef * recurrent_state["distill_loss"]
        # Penalize expansive fixed points while allowing the learned
        # contractive Euler step to approach one near convergence.
        contraction_budget = float(getattr(config, "recurrent_contraction_budget", 1.0))
        contraction_coef = float(getattr(config, "recurrent_contraction_coef", 0.0))
        if contraction_coef > 0 and "contraction" in recurrent_state:
            loss = loss + contraction_coef * (
                recurrent_state["contraction"] - contraction_budget
            ).clamp_min(0.0).pow(2)
    # Self-speculative draft exit: KL(full.detach() || draft-depth logits),
    # computed by ChronosForCausalLM.forward when draft_exit_kl_coef > 0.
    draft_kl = getattr(model, "last_draft_exit_kl", None)
    draft_coef = float(getattr(config, "draft_exit_kl_coef", 0.0) or 0.0)
    if draft_kl is not None and draft_coef > 0.0:
        loss = loss + draft_coef * draft_kl
    return loss


def collect_offload_training_metrics(
    model,
    lookahead_probs: Optional[torch.Tensor],
    config,
) -> dict[str, float]:
    router_4d = collect_router_probs(model, with_grad=False)
    if router_4d is None:
        return {}
    router_mean = router_4d.mean(dim=2)
    return router_offload_metrics(
        router_mean,
        lookahead_probs.detach() if lookahead_probs is not None else None,
        int(getattr(config, "lookahead_steps", 0) or 0),
        int(getattr(config, "num_experts_per_tok", 1) or 1),
    )


def router_kl_anchor(
    current_router_probs: torch.Tensor,
    ref_router_probs: torch.Tensor,
    lambda_anchor: float,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KL(current || reference) over routing distributions, scaled by λ.

    Both inputs are layer-averaged ``[B, S, E]`` distributions (post-softmax).
    Reference is treated as a fixed teacher (no grad needed; caller passes
    a detached tensor). Reduces to a mean over real positions.
    """
    if lambda_anchor <= 0.0:
        return current_router_probs.new_zeros(())
    eps = 1e-9
    current_router_probs = current_router_probs.float()
    ref_router_probs = ref_router_probs.detach().float()
    kl = (current_router_probs * (
        current_router_probs.clamp_min(eps).log()
        - ref_router_probs.clamp_min(eps).log()
    )).sum(dim=-1)
    if token_mask is None:
        return lambda_anchor * kl.mean()
    keep = token_mask[:kl.shape[0], :kl.shape[1]].float()
    return lambda_anchor * (kl * keep).sum() / keep.sum().clamp_min(1)


def capture_reference_routing(model, calibration_batch, device, *, modality_inputs=None, modality_mask=None) -> torch.Tensor:
    """Run `model` in eval mode on the calibration batch, return the
    layer-averaged routing distribution as a detached reference for the
    `router_kl_anchor` term.

    The calibration batch is a single ``input_ids`` tensor (already on
    device-or-not is handled here). Returns ``[B, S, E]`` detached.
    """
    from chronos.trainer.paged_store import training_evaluation
    with training_evaluation(model, device) as masks:
        ids = calibration_batch.to(device)
        if modality_inputs:
            modality_inputs = {k: v.to(device) for k, v in modality_inputs.items()}
        if modality_mask is not None:
            modality_mask = modality_mask.to(device)
        try:
            _ = model(ids, use_cache=False, modality_inputs=modality_inputs, modality_mask=modality_mask,
                      available_expert_masks=masks, logits_to_keep=1)
        except TypeError:
            _ = model(ids)  # plain HF-style models without the Chronos kwargs
        router_4d = collect_iteration_router_probs(model)
        if router_4d is None:
            ref = None
        else:
            ref = router_4d.mean(dim=2).detach()
    return ref
