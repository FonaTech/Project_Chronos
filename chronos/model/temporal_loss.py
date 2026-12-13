import math

import torch
import torch.nn.functional as F


def real_token_mask_torch(labels: torch.Tensor, *, aligned: bool = False) -> torch.Tensor:
    """``[B, S]`` bool real-token mask of a right-padded batch (HF labels: the
    loss shifts).  A row's real tokens end at its last supervised label; later
    positions are padding.  Prompt tokens stay real.  Same rule as the MLX
    ``trainer.real_token_mask(labels)``. With pre-shifted preference labels
    the final target may also appear one position later in the input."""
    pos = torch.arange(labels.shape[1], device=labels.device)
    last = torch.where(labels != -100, pos[None, :], torch.full_like(labels, -1)).max(dim=1).values
    return (last[:, None] >= 0) & (pos[None, :] <= (last + int(aligned))[:, None])


def _lookahead_groups(lookahead_probs: torch.Tensor) -> torch.Tensor:
    """Normalize legacy 4-D and v2 group-aware 5-D predictions."""
    if lookahead_probs.dim() == 4:
        return lookahead_probs.unsqueeze(3)
    if lookahead_probs.dim() == 5:
        return lookahead_probs
    raise ValueError(
        "lookahead_probs must be [B,S,K,E] or [B,S,K,G,E], got "
        f"{tuple(lookahead_probs.shape)}"
    )


def _teacher_groups(teacher: torch.Tensor, groups: int) -> torch.Tensor:
    """Map [B,S,E] or [B,S,L,E] teachers onto recurrent groups."""
    if teacher.dim() == 3:
        return teacher.unsqueeze(2).expand(-1, -1, groups, -1)
    if teacher.dim() != 4:
        raise ValueError(f"teacher router probs have invalid shape {tuple(teacher.shape)}")
    if teacher.shape[2] == groups:
        return teacher
    # Deterministic nearest-layer mapping keeps gradients/metrics stable when
    # physical layer count differs from recurrent group count.
    indices = torch.linspace(0, teacher.shape[2] - 1, groups, device=teacher.device).round().long()
    return teacher.index_select(2, indices)


def _pair_mean(values, token_mask, segments, offset):
    keep = None if token_mask is None else token_mask[:, :-offset] & token_mask[:, offset:]
    if segments is not None:
        same = segments[:, :-offset] == segments[:, offset:]
        keep = same if keep is None else keep & same
    if keep is None:
        return values.mean()
    while keep.ndim < values.ndim:
        keep = keep.unsqueeze(-1)
    keep = keep.expand_as(values)
    return (values * keep).sum() / keep.sum().clamp_min(1)


def temporal_locality_loss(expert_probs_seq: torch.Tensor, token_mask=None, segments=None, grad_span=0) -> torch.Tensor:
    """
    Penalizes large routing distribution shifts between adjacent time steps.

    L_temporal = (1/T) * sum_{t=2}^{T} ||E_t - E_{t-1}||_2^2

    Args:
        expert_probs_seq: [B, T, num_experts]  per-step routing probabilities
    Returns:
        scalar loss
    """
    prev = expert_probs_seq[:, :-1]
    if grad_span > 0 and prev.shape[1] > 1:
        edge = torch.arange(prev.shape[1], device=prev.device) % grad_span == grad_span - 1
        prev = torch.where(edge[None, :, None], prev.detach(), prev)
    diff = expert_probs_seq[:, 1:, :] - prev
    return _pair_mean(diff.square().sum(dim=-1), token_mask, segments, 1)


def router_locality_loss(
    expert_probs_seq: torch.Tensor,
    num_experts_per_tok: int,
    token_mask=None, segments=None,
) -> torch.Tensor:
    """Encourage adjacent tokens to keep overlapping routed expert sets.

    The loss maximizes probability mass at time t+1 assigned to the top-k set
    from time t. It is a differentiable proxy for expert working-set locality,
    which directly reduces lazy/offload cache churn.
    """
    if expert_probs_seq is None or expert_probs_seq.shape[1] <= 1:
        return expert_probs_seq.new_zeros(()) if expert_probs_seq is not None else torch.tensor(0.0)
    B, S, E = expert_probs_seq.shape
    top_k = max(1, min(int(num_experts_per_tok or 1), E))
    prev = expert_probs_seq[:, :-1, :].detach()
    cur = expert_probs_seq[:, 1:, :]
    target_ids = torch.topk(prev, k=top_k, dim=-1).indices
    target_mask = F.one_hot(target_ids, num_classes=E).sum(dim=-2).to(cur.dtype)
    overlap_mass = (cur * target_mask).sum(dim=-1).clamp_min(1e-9)
    return _pair_mean(-torch.log((overlap_mass / top_k).clamp_min(1e-9)), token_mask, segments, 1)


def _window_cluster_mass(router_4d: torch.Tensor, membership: torch.Tensor, window: int, token_mask=None):
    """Cluster mass and real-token weight per window, including a final partial window."""
    B, S, V, E = router_4d.shape
    C = int(membership.shape[1])
    w = S if int(window or 0) <= 0 else min(int(window), S)
    if C <= 1:
        return None
    mass = router_4d.float().mean(dim=2) @ membership.to(router_4d.device, torch.float32)
    keep = torch.ones_like(mass[..., 0]) if token_mask is None else token_mask.float()
    tail = (-S) % w
    counts = F.pad(keep, (0, tail)).reshape(B, -1, w).sum(dim=2).reshape(-1)
    totals = F.pad(mass * keep[..., None], (0, 0, 0, tail)).reshape(B, -1, w, C).sum(dim=2).reshape(-1, C)
    return totals / counts.clamp_min(1)[:, None], counts / counts.sum().clamp_min(1)


def _entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp_min(1e-9)
    return -(p * p.log()).sum(dim=-1)


def cluster_spill(p: torch.Tensor, budget: int) -> torch.Tensor:
    """Per unit, the cluster mass outside its ``budget`` heaviest clusters (``[..., C]`` -> ``[...]``).  The ranking
    is held fixed, so the gradient moves mass into the unit's top clusters and leaves the split among them free;
    ``budget >= C`` gives 0.  MLX twin: ``chronos.mlx.training.trainer._cluster_spill``."""
    if budget >= int(p.shape[-1]):
        return p.new_zeros(p.shape[:-1])
    outside = torch.ones_like(p).scatter(-1, p.detach().topk(budget, dim=-1).indices, 0.0)
    return (p * outside).sum(dim=-1)


def dispatch_mass(router_4d: torch.Tensor, top_k: int) -> torch.Tensor:
    """Router probabilities kept on each dispatch's top-k experts and renormalized; the gradient reaches those k
    entries.  MLX twin: ``chronos.mlx.training.trainer._dispatch_mass``."""
    k = max(1, min(int(top_k or 1), int(router_4d.shape[-1])))
    idx = router_4d.detach().topk(k, dim=-1).indices
    sel = router_4d * torch.zeros_like(router_4d).scatter(-1, idx, 1.0)
    return sel / sel.sum(dim=-1, keepdim=True).clamp_min(1e-9)


def cluster_locality_loss(
    router_4d: torch.Tensor,
    membership: torch.Tensor,
    window: int = 0,
    budget: int = 0,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cluster-locality constraint over a stream and its recurrent iterations.

    ``router_4d`` is ``[B, S, V, E]``: every MoE dispatch (V = virtual layers,
    so a recurrent group contributes one slice per loop iteration).
    ``membership`` is the ``[E, C]`` one-hot expert→cluster map that the lazy
    store pages by.  For each window of ``window`` tokens (0 = the whole
    sequence) the routing mass per cluster is averaged over its tokens *and*
    all its dispatches, giving ``p_w``.  The loss is

        1 − I(window; cluster) / log C,   I = H(mean_w p_w) − mean_w H(p_w)

    Low ``H(p_w)`` keeps a stream, across tokens, layers and loop
    iterations, inside few clusters: the pages one cluster read serves.
    High ``H(mean_w p_w)`` spreads different windows over different
    clusters, so experts specialise per stream instead of collapsing onto
    one cluster.  Range ``[0, 1]``; one window in the batch gives no signal.
    """
    if router_4d is None or router_4d.dim() != 4:
        return torch.tensor(0.0)
    pooled = _window_cluster_mass(router_4d, membership, window, token_mask)
    if pooled is None:
        return router_4d.new_zeros(())
    pw, weight = pooled
    marginal = (pw * weight[:, None]).sum(dim=0)
    log_c = math.log(int(membership.shape[1]))
    if budget > 0:      # budget objective: balance over clusters + mass outside each window's top clusters
        loss = 1.0 - _entropy(marginal) / log_c + (cluster_spill(pw, budget) * weight).sum()
        return torch.where(weight.sum() > 0, loss, 0.0)
    mutual = _entropy(marginal) - (_entropy(pw) * weight).sum()
    return torch.where(weight.sum() > 0, 1.0 - mutual / log_c, 0.0)


def segment_cluster_loss(router_4d: torch.Tensor, membership: torch.Tensor, segments,
                         token_mask: torch.Tensor | None = None, budget: int = 0) -> torch.Tensor:
    """``1 − I(segment; cluster)/log C`` with the batch's documents as streams.

    ``segments`` ``[B, S]`` is ``chronos.expert_clusters.segment_ids(input_ids,
    window)``: documents found from the tokens' own separators, long ones cut
    into window-sized parts.  Each segment's cluster mass is averaged over its
    real tokens (``token_mask``, default all) and every dispatch; segments
    weigh by real-token count.  A fixed window that straddles two packed
    documents rewards routing both into one cluster, so the split it learns
    can follow position instead of content; with documents as the unit, the
    way to keep each one inside a cluster while the batch spreads over all
    clusters is to send similar documents to the same cluster.
    """
    from chronos.expert_clusters import segment_index
    if router_4d is None or router_4d.dim() != 4:
        return torch.tensor(0.0)
    B, S, V, E = router_4d.shape
    C = int(membership.shape[1])
    inv, n = segment_index(segments)
    if C <= 1 or n <= 1:
        return router_4d.new_zeros(())
    mass = torch.einsum("bsve,ec->bsc", router_4d.float(),
                        membership.to(router_4d.device, torch.float32)).reshape(B * S, C) / V
    m = (torch.ones(B * S, device=router_4d.device) if token_mask is None
         else token_mask.reshape(B * S).to(router_4d.device, torch.float32))
    idx = torch.as_tensor(inv, device=router_4d.device, dtype=torch.long)
    total = mass.new_zeros(n, C).index_add(0, idx, mass * m[:, None])
    count = mass.new_zeros(n).index_add(0, idx, m)
    enough = (count > 0).sum() > 1
    ps = total / count.clamp_min(1.0)[:, None]
    weight = count / count.sum().clamp_min(1.0)
    marginal = (ps * weight[:, None]).sum(dim=0)
    if budget > 0:      # budget objective (see cluster_locality_loss)
        loss = 1.0 - _entropy(marginal) / math.log(C) + (cluster_spill(ps, budget) * weight).sum()
        return torch.where(enough, loss, 0.0)
    mutual = _entropy(marginal) - (_entropy(ps) * weight).sum()
    return torch.where(enough, 1.0 - mutual / math.log(C), 0.0)


def cluster_routing_metrics(router_4d: torch.Tensor, membership: torch.Tensor, top_k: int,
                            window: int = 0) -> dict[str, float]:
    """Detached diagnostics of the cluster constraint (normalised entropies, clusters touched)."""
    if router_4d is None or router_4d.dim() != 4:
        return {}
    with torch.no_grad():
        B, S, V, E = router_4d.shape
        C = int(membership.shape[1])
        w = S if int(window or 0) <= 0 else min(int(window), S)
        pooled = _window_cluster_mass(router_4d, membership, window)
        if pooled is None:
            return {}
        pw, weight = pooled
        log_c = math.log(C)
        k = max(1, min(int(top_k), E))
        cid = membership.to(router_4d.device).argmax(dim=-1)[router_4d.float().topk(k, dim=-1).indices]
        hit = torch.zeros(B, S, V, C, device=router_4d.device).scatter_(-1, cid, 1.0)
        hit = F.pad(hit.amax(dim=2), (0, 0, 0, (-S) % w))
        touched = hit.reshape(B, -1, w, C).amax(dim=2).sum(dim=-1)
        return {
            "cluster_window_entropy": float((_entropy(pw) * weight).sum() / log_c),
            "cluster_marginal_entropy": float(_entropy((pw * weight[:, None]).sum(dim=0)) / log_c),
            "clusters_per_window": float((touched.flatten() * weight).sum()),
        }


def router_offload_metrics(
    router_probs: torch.Tensor,
    lookahead_probs: torch.Tensor = None,
    lookahead_steps: int = 0,
    num_experts_per_tok: int = 1,
) -> dict[str, float]:
    """Return detached routing metrics used by logs and checkpoint verify."""
    if router_probs is None or router_probs.shape[1] <= 0:
        return {}
    with torch.no_grad():
        probs = router_probs.detach()
        B, S, E = probs.shape
        top_k = max(1, min(int(num_experts_per_tok or 1), E))
        top_ids = torch.topk(probs, k=top_k, dim=-1).indices
        flat = top_ids.reshape(-1)
        working_set = float(torch.unique(flat).numel())
        out = {
            "expert_working_set": working_set,
            "router_adjacent_jaccard": 1.0,
            "lookahead_topk_recall": 0.0,
            "lookahead_union_recall": 0.0,
        }
        if S > 1:
            prev = F.one_hot(top_ids[:, :-1, :], num_classes=E).sum(dim=-2).bool()
            cur = F.one_hot(top_ids[:, 1:, :], num_classes=E).sum(dim=-2).bool()
            inter = (prev & cur).sum(dim=-1).float()
            union = (prev | cur).sum(dim=-1).float().clamp_min(1.0)
            out["router_adjacent_jaccard"] = float((inter / union).mean().item())
        if lookahead_probs is not None and lookahead_steps > 0 and S > 1:
            # Operational dashboard metrics are layer-averaged; reduce the
            # v2 group head only here while all training losses retain the
            # full [B,S,K,G,E] supervision.
            if lookahead_probs.dim() == 5:
                lookahead_probs = lookahead_probs.mean(dim=3)
            K = min(int(lookahead_steps), int(lookahead_probs.shape[2]) - 1)
            recalls = []
            union_recalls = []
            pred_budget = max(top_k, min(E, top_k * max(1, K)))
            for k in range(1, K + 1):
                if S - k <= 0:
                    continue
                target = F.one_hot(top_ids[:, k:, :], num_classes=E).sum(dim=-2).bool()
                pred_ids = torch.topk(lookahead_probs[:, :-k, k, :], k=top_k, dim=-1).indices
                pred = F.one_hot(pred_ids, num_classes=E).sum(dim=-2).bool()
                recalls.append(((pred & target).sum(dim=-1).float() / float(top_k)).mean())
            if K > 0 and S - K > 0:
                union_target = torch.zeros(B, S - K, E, dtype=torch.bool, device=probs.device)
                for k in range(1, K + 1):
                    union_target |= F.one_hot(top_ids[:, k:k + S - K, :], num_classes=E).sum(dim=-2).bool()
                union_target_count = union_target.sum(dim=-1).float().clamp_min(1.0)
                pred_ids = torch.topk(lookahead_probs[:, :S - K, 1:, :].amax(dim=2), k=pred_budget, dim=-1).indices
                pred_union = F.one_hot(pred_ids, num_classes=E).sum(dim=-2).bool()
                union_recalls.append(((pred_union & union_target).sum(dim=-1).float() / union_target_count).mean())
            if recalls:
                out["lookahead_topk_recall"] = float(torch.stack(recalls).mean().item())
            if union_recalls:
                out["lookahead_union_recall"] = float(torch.stack(union_recalls).mean().item())
        return out


def load_balance_loss(
    router_logits: torch.Tensor,
    num_experts: int,
    num_experts_per_tok: int,
) -> torch.Tensor:
    """
    Standard auxiliary load-balancing loss (Switch-Transformer style, E·Σ f_i·P_i over top-k).

    Args:
        router_logits: [N, num_experts]  (N = B*S flattened)
    Returns:
        scalar loss
    """
    scores = F.softmax(router_logits, dim=-1)
    _, topk_idx = torch.topk(scores, k=num_experts_per_tok, dim=-1, sorted=False)
    load = F.one_hot(topk_idx, num_experts).float().mean(0)
    return (load * scores.mean(0)).sum() * num_experts


def lookahead_supervision_loss(
    lookahead_probs: torch.Tensor,
    teacher_router_probs: torch.Tensor,
    lookahead_steps: int,
    token_mask=None, segments=None,
) -> torch.Tensor:
    """
    Teacher-forcing loss for the LookaheadRouter.

    At time t the router predicts the routing distribution at t+k for
    k ∈ {1..lookahead_steps}. We supervise those predictions with the
    *actual* layer-averaged router probabilities from step t+k (stop-grad).

    Formulation (soft-target cross-entropy, equivalent to forward KL
    up to a teacher entropy constant):

        L = (1 / K) · Σ_{k=1..K} [ - mean_{t} Σ_e P_{t+k}[e] · log Q_t^(k)[e] ]

    Args:
        lookahead_probs:       [B, S, K+1, E] — softmax'd output of
                                LookaheadRouter. Index 0 = current step,
                                indices 1..K = future-step predictions.
        teacher_router_probs:  [B, S, E]       — layer-averaged real router
                                probabilities. Caller MUST pass a detached
                                (stop-grad) tensor.
        lookahead_steps:       K, how many future steps to supervise.

    Returns:
        scalar loss. Zero when the sequence is too short to form a pair.
    """
    if lookahead_probs is None or teacher_router_probs is None:
        return lookahead_probs.new_zeros(()) if lookahead_probs is not None else \
               teacher_router_probs.new_zeros(())

    lookahead_probs = _lookahead_groups(lookahead_probs)
    B, S, Kp1, G, E = lookahead_probs.shape
    K = min(lookahead_steps, Kp1 - 1)
    if K <= 0 or S <= 1:
        return lookahead_probs.new_zeros(())

    teacher = _teacher_groups(teacher_router_probs, G)
    total = lookahead_probs.new_zeros(())
    valid_terms = 0
    for k in range(1, K + 1):
        if S - k <= 0:
            continue
        teacher_k = teacher[:, k:, :, :]
        pred_k = lookahead_probs[:, :-k, k, :, :]
        # Soft-target CE: −Σ_e P · log Q
        log_pred = pred_k.clamp_min(1e-9).log()
        ce = -(teacher_k * log_pred).sum(dim=-1)        # [B, S-k]
        total = total + _pair_mean(ce, token_mask, segments, k)
        valid_terms += 1
    if valid_terms == 0:
        return lookahead_probs.new_zeros(())
    return total / valid_terms


def lookahead_topk_hit_loss(
    lookahead_probs: torch.Tensor,
    teacher_router_probs: torch.Tensor,
    lookahead_steps: int,
    num_experts_per_tok: int,
    token_mask=None, segments=None,
) -> torch.Tensor:
    """
    Differentiable top-k recall proxy for prefetch quality.

    For each future offset k, take the real future router top-k set as a
    stop-grad target and maximize the predicted probability mass assigned to
    that set. This complements the soft CE objective with the operational
    metric that matters to offloading: did the predicted buffer include the
    experts that will be needed soon?
    """
    if lookahead_probs is None or teacher_router_probs is None:
        return lookahead_probs.new_zeros(()) if lookahead_probs is not None else \
               teacher_router_probs.new_zeros(())

    lookahead_probs = _lookahead_groups(lookahead_probs)
    B, S, Kp1, G, E = lookahead_probs.shape
    K = min(int(lookahead_steps), Kp1 - 1)
    top_k = max(1, min(int(num_experts_per_tok or 1), E))
    if K <= 0 or S <= 1:
        return lookahead_probs.new_zeros(())

    teacher = _teacher_groups(teacher_router_probs.detach(), G)
    total = lookahead_probs.new_zeros(())
    valid_terms = 0
    for k in range(1, K + 1):
        if S - k <= 0:
            continue
        teacher_k = teacher[:, k:, :, :]
        pred_k = lookahead_probs[:, :-k, k, :, :]
        target_ids = torch.topk(teacher_k, k=top_k, dim=-1).indices
        target_mask = F.one_hot(target_ids, num_classes=E).sum(dim=-2).to(pred_k.dtype)
        hit_mass = (pred_k * target_mask).sum(dim=-1).clamp_min(1e-9)
        # Divide by top_k so a uniform predictor has comparable scale across
        # top-k values; minimizing -log mass rewards covering the set.
        total = total + _pair_mean(-torch.log((hit_mass / top_k).clamp_min(1e-9)), token_mask, segments, k)
        valid_terms += 1
    if valid_terms == 0:
        return lookahead_probs.new_zeros(())
    return total / valid_terms


def lookahead_union_loss(
    lookahead_probs: torch.Tensor,
    teacher_router_probs: torch.Tensor,
    lookahead_steps: int,
    num_experts_per_tok: int,
    token_mask=None, segments=None,
) -> torch.Tensor:
    """Predict the union of experts needed over the future prefetch window."""
    if lookahead_probs is None or teacher_router_probs is None:
        return lookahead_probs.new_zeros(()) if lookahead_probs is not None else \
               teacher_router_probs.new_zeros(())
    lookahead_probs = _lookahead_groups(lookahead_probs)
    B, S, Kp1, G, E = lookahead_probs.shape
    K = min(int(lookahead_steps), Kp1 - 1)
    top_k = max(1, min(int(num_experts_per_tok or 1), E))
    if K <= 0 or S <= K:
        return lookahead_probs.new_zeros(())
    teacher = _teacher_groups(teacher_router_probs.detach(), G)
    union_target = torch.zeros(B, S - K, G, E, dtype=lookahead_probs.dtype, device=lookahead_probs.device)
    for k in range(1, K + 1):
        target_ids = torch.topk(teacher[:, k:k + S - K, :, :], k=top_k, dim=-1).indices
        union_target = torch.maximum(
            union_target,
            F.one_hot(target_ids, num_classes=E).sum(dim=-2).to(union_target.dtype),
        )
    pred_union = lookahead_probs[:, :S - K, 1:K + 1, :, :].amax(dim=2)
    hit_mass = (pred_union * union_target).sum(dim=-1).clamp_min(1e-9)
    target_count = union_target.sum(dim=-1).clamp_min(1.0)
    return _pair_mean(-torch.log((hit_mass / target_count).clamp_min(1e-9)), token_mask, segments, K)


def total_loss(
    ce_loss: torch.Tensor,
    balance_loss: torch.Tensor,
    expert_probs_seq: torch.Tensor,
    lambda1: float,
    lambda2: float,
    *,
    lookahead_probs: torch.Tensor = None,
    teacher_probs: torch.Tensor = None,
    lookahead_steps: int = 0,
    lambda_lookahead: float = 0.0,
    lambda_lookahead_topk: float = 0.0,
    lambda_lookahead_union: float = 0.0,
    lambda_router_locality: float = 0.0,
    num_experts_per_tok: int = 1,
) -> torch.Tensor:
    """
    L_total = L_CE + λ1·L_balance + λ2·L_temporal + λ_lookahead·L_lookahead

    The lookahead term is only applied when `lookahead_probs`, `teacher_probs`
    and `lambda_lookahead > 0` are all provided — preserves the M1-era
    signature for legacy callers.
    """
    loss = ce_loss + lambda1 * balance_loss + lambda2 * temporal_locality_loss(expert_probs_seq)
    if lambda_router_locality > 0.0:
        loss = loss + lambda_router_locality * router_locality_loss(
            expert_probs_seq, num_experts_per_tok,
        )
    if (
        lookahead_probs is not None
        and teacher_probs is not None
        and lambda_lookahead > 0.0
        and lookahead_steps > 0
    ):
        loss = loss + lambda_lookahead * lookahead_supervision_loss(
            lookahead_probs, teacher_probs, lookahead_steps,
        )
    if (
        lookahead_probs is not None
        and teacher_probs is not None
        and lambda_lookahead_topk > 0.0
        and lookahead_steps > 0
    ):
        loss = loss + lambda_lookahead_topk * lookahead_topk_hit_loss(
            lookahead_probs, teacher_probs, lookahead_steps, num_experts_per_tok,
        )
    if (
        lookahead_probs is not None
        and teacher_probs is not None
        and lambda_lookahead_union > 0.0
        and lookahead_steps > 0
    ):
        loss = loss + lambda_lookahead_union * lookahead_union_loss(
            lookahead_probs, teacher_probs, lookahead_steps, num_experts_per_tok,
        )
    return loss


def iteration_cluster_spread(probs5: torch.Tensor, membership: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Iteration-axis cluster locality over ``probs5`` ``[B, S, G, D, E]`` (G recurrent layers, D loop iterations).

    Per token and layer: total variation between each iteration's cluster-mass distribution and the mean over
    its iterations, averaged.  0 = every iteration routes into the same clusters, so one cluster read serves
    them all; experts inside a cluster may still differ.  Twin of ``mlx.training.trainer._iteration_cluster_spread``.
    """
    _b, _s, _g, d, _e = probs5.shape
    if d < 2 or int(membership.shape[1]) <= 1:
        return probs5.new_zeros(())
    mass = torch.einsum("bsgde,ec->bsgdc", probs5.float(), membership.to(probs5.device, torch.float32))
    spread = 0.5 * (mass - mass.mean(dim=3, keepdim=True)).abs().sum(dim=-1)
    per_token = spread.mean(dim=(2, 3))
    if token_mask is None:
        return per_token.mean()
    m = token_mask.to(per_token.dtype)
    return (per_token * m).sum() / m.sum().clamp_min(1.0)
