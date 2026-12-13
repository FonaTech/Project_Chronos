"""Reopen exported checkpoints and score individual windows and actual expert choices.

These metrics use teacher-forced predictions, no generation or routing oracle.
Per-window scores make a paired comparison possible without storing token IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .train import ROOT, validation_rows
else:
    from train import ROOT, validation_rows


def prefixes(rows):
    """Identify repeated bigram contexts using only tokens seen by the model."""
    mask = np.zeros((len(rows), rows.shape[1] - 1), dtype=bool)
    for n, row in enumerate(rows):
        seen = set()
        previous = None
        for i, token in enumerate(row[:-1]):
            if token == 0:
                seen.clear()
                previous = None
                continue
            if previous is not None:
                key = (previous, token)
                mask[n, i] = key in seen
                seen.add(key)
            previous = token
    return mask


def predictions(hidden, weight, labels, chunk):
    """Evaluate the tied or untied readout in bounded FP32 chunks."""
    import mlx.core as mx
    h = hidden.reshape(-1, hidden.shape[-1])
    targets = labels.reshape(-1)
    scores = []
    for start in range(0, h.shape[0], chunk):
        part = slice(start, start + chunk)
        logits = h[part].astype(mx.float32) @ weight.astype(mx.float32).T
        target = targets[part, None]
        y = mx.take_along_axis(logits, target, axis=1)
        nll = mx.logsumexp(logits - y, axis=-1)
        correct = mx.argmax(logits, axis=1) == target[:, 0]
        # As with argmax, prefer the lower vocabulary index for equal logits.
        tie = (logits == y) & (mx.arange(logits.shape[-1]) < target)
        top5 = mx.sum((logits > y) | tie, axis=-1) < 5
        score = mx.stack((nll, correct.astype(mx.float32), top5.astype(mx.float32)), axis=1)
        mx.eval(score)
        scores.append(np.asarray(score))
    return np.concatenate(scores).reshape(*labels.shape, 3)


def quality(values):
    ce, top1, top5 = np.mean(values.reshape(-1, 3), axis=0, dtype=np.float64)
    return dict(tokens=values.size // 3, ce=float(ce), ppl=math.exp(ce),
                top1=float(top1), top5=float(top5))


def routing_summary(counts):
    distribution = counts / np.maximum(1, counts.sum(axis=1, keepdims=True))
    entropy = -(distribution * np.log(np.maximum(distribution, 1e-20))).sum(axis=1)
    uniform = 1 / counts.shape[1]
    return dict(selections=int(counts.sum()), counts=counts.tolist(),
                effective_experts=np.exp(entropy).tolist(),
                load_cv=(distribution.std(axis=1) / uniform).tolist(),
                inactive_pairs=int((counts == 0).sum()),
                unused_ids=int((counts.sum(axis=0) == 0).sum()),
                most_used=float(distribution.max()))


def context_pairs(samples, prefix=128, continuation=32, delimiter=0, fixed_tail=0):
    """Pair unrelated windows within a source. Each suffix has two possible histories.

    Alternating rows are reciprocal controls, so replacing a history never
    changes the frequency of a word in the target set. Use only uninterrupted
    excerpts. No candidate order, eligibility or length depends on a model.
    """
    rng = np.random.default_rng(11067)
    groups = {}
    width = prefix + continuation
    if not 0 <= fixed_tail < prefix:
        raise ValueError("the fixed tail must be shorter than the prefix")
    for name, rows in samples:
        if width > rows.shape[1] or prefix < 1 or continuation < 1:
            raise ValueError("prefix and continuation must fit in a validation window")
        excerpts = rows[:, -width:]
        valid = excerpts[~np.any(excerpts == delimiter, axis=1)]
        groups[name] = valid[rng.permutation(len(valid))]
    count = 2 * (min(map(len, groups.values())) // 2)
    if not count:
        raise ValueError("at least two uninterrupted windows are required per source")
    for name, rows in groups.items():
        natural = rows[:count]
        swapped = natural.copy()
        cut = prefix - fixed_tail
        swapped[:, :cut] = natural[np.arange(count) ^ 1, :cut]
        yield name, natural, swapped


def contrast_summary(gains):
    """One exchangeable unit is a pair of paragraphs, not one target token."""
    by_suffix = gains.mean(axis=-1)
    by_pair = by_suffix.reshape(-1, 2).mean(axis=-1)
    def accuracy(d):
        return float(((d > 0) + .5 * (d == 0)).mean())
    return dict(pairs=len(by_pair), mean_gain=float(by_pair.mean()),
                suffix_accuracy=accuracy(by_suffix), pair_accuracy=accuracy(by_pair))


def contrast(model, samples, batch, depth=None, prefix=128, continuation=32, fixed_tail=32):
    """Keep the last 32 tokens before the target identical to rule out seam detection."""
    import mlx.core as mx
    digest = hashlib.sha256()
    def losses(rows):
        parts = []
        for off in range(0, len(rows), batch):
            sample = mx.array(rows[off:off + batch])
            hidden, _, _ = model(sample[:, :-1], return_hidden=True, recurrent_depth=depth)
            h = hidden[:, prefix-1:].astype(mx.float32)
            logits = h @ model.head_weight().astype(mx.float32).T
            target = sample[:, prefix:, None]
            gold = mx.take_along_axis(logits, target, axis=-1)
            nll = mx.logsumexp(logits - gold, axis=-1)
            parts.append(np.asarray(nll, dtype=np.float64))
        return np.concatenate(parts)

    groups, paired = {}, []
    for source, natural, swapped in context_pairs(samples, prefix, continuation, fixed_tail=fixed_tail):
        digest.update(natural.astype("<i4", copy=False).tobytes())
        digest.update(swapped.astype("<i4", copy=False).tobytes())
        correct, other = losses(natural), losses(swapped)
        gains = other - correct
        paired.append(gains)
        groups[source] = dict(**contrast_summary(gains), natural_ce=float(correct.mean()),
                              swapped_ce=float(other.mean()),
                              pair_gains=gains.reshape(-1, 2 * continuation).mean(axis=-1).tolist())
    all_gains = np.concatenate(paired)
    return dict(prefix=prefix, continuation=continuation, fixed_tail=fixed_tail, data_sha256=digest.hexdigest(),
                **contrast_summary(all_gains), first_eight=contrast_summary(all_gains[:, :8]),
                by_source=groups)


def score(model, samples, batch, depth):
    import mlx.core as mx
    from chronos.expert_clusters import segment_ids_mx
    from chronos.mlx.kv_quant import entry_nbytes
    from ui.estimator import ArchConfig, kv_cache_bytes
    cfg = model.config
    arch = ArchConfig.from_config(cfg)
    arch.dtype = str(model.embed_tokens.weight.dtype).split(".")[-1]
    hist = np.zeros((cfg.num_hidden_layers, cfg.num_experts), np.int64)
    windows, per_source = {}, {}
    arrays, repeats = [], []
    kv_bytes, kv_slots = None, None
    routed_ids = "recorded"
    execution_sum, mass_sum, token_count = 0, 0.0, 0
    for name, rows in samples:
        scores = []
        for start in range(0, len(rows), batch):
            sample = mx.array(rows[start:start + batch])
            x = sample[:, :-1]
            segments = segment_ids_mx(x) if cfg.document_masking else None
            hidden, _, kv = model(x, return_hidden=True, recurrent_depth=depth, segments=segments)
            values = predictions(hidden, model.head_weight(), sample[:, 1:], cfg.ce_chunk_size or 1024)
            scores.append(values)
            if kv_bytes is None:
                kv_bytes, kv_slots = sum(map(entry_nbytes, kv)) // len(sample), len(kv)
                expected = kv_cache_bytes(arch, x.shape[1])
                if kv_bytes != expected:
                    raise AssertionError(f"KV bytes at {x.shape[1]}: actual {kv_bytes}, expected {expected}")
            n = int(x.size)
            token_count += n
            state = model.last_recurrent_state
            if state is not None:
                mass_sum += n * float(state["depth_used"].astype(mx.float32).mean().item())
            else:
                mass_sum += n
            for li, layer in enumerate(model.layers):
                chosen = getattr(layer.mlp, "iteration_topk_indices", None)
                if chosen is None:
                    # The archived baseline stored probabilities only. Its
                    # per-iteration routing selects top-k on each dispatch.
                    # Never reconstruct restricted or shared routes this way.
                    if (getattr(cfg, "router_scope", "per_iteration") != "per_iteration"
                            or getattr(cfg, "recurrent_later_topk", 0)):
                        raise ValueError("a shared or reduced route needs recorded dispatch ids")
                    routed_ids = "reconstructed from per-iteration probabilities"
                    k = cfg.num_experts_per_tok
                    chosen = [mx.argpartition(-p.reshape(-1, cfg.num_experts), kth=k - 1, axis=-1)[:, :k]
                              for p in layer.mlp.iteration_router_probs]
                execution_sum += n * len(chosen)
                idx = mx.concatenate([v.reshape(-1) for v in chosen])
                hist[li] += np.bincount(np.asarray(idx).astype(np.int32), minlength=cfg.num_experts)
        values = np.concatenate(scores)
        arrays.append(values)
        repeats.append(prefixes(rows))
        per_source[name] = quality(values)
        windows[name] = values.mean(axis=1, dtype=np.float64).tolist()
    all_values, repeated = np.concatenate(arrays), np.concatenate(repeats)
    return dict(**quality(all_values), sources=per_source, windows=windows,
                repeated_context=quality(all_values[repeated]) if repeated.any() else None,
                new_context=quality(all_values[~repeated]) if (~repeated).any() else None,
                kv_bytes=kv_bytes, kv_slots=kv_slots, routes=routing_summary(hist), routed_ids=routed_ids,
                executed_blocks=execution_sum / token_count, mean_depth=mass_sum / token_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Output of train.py")
    parser.add_argument("--source", type=Path, default=ROOT, help="Use the same inference implementation as the run")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, help="Default matches training microbatch")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--contrast", action="store_true",
                        help="Swap the first 96 out of 128 context tokens, predict the same 32 following tokens")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.source.resolve()))
    import mlx.core as mx
    from chronos.config_schema import file_sha256
    from chronos.model.checkpoint import chronos_config_from_checkpoint
    from chronos.mlx.training.trainer import _load_mlx_from_checkpoint
    from chronos.mlx.training.telemetry import code_fingerprint
    mx.set_cache_limit(1024**3)
    result = json.loads((args.run / "results.json").read_text())
    if code_fingerprint()["sha256"] != result["code"]:
        raise RuntimeError("use --source with the same model implementation as training")
    weights = args.run / "chronos_pretrain.pth"
    assert file_sha256(str(weights)) == result["weights_sha256"]
    cfg, _ = chronos_config_from_checkpoint(str(weights))
    model = _load_mlx_from_checkpoint(cfg, str(weights), "bfloat16")
    model.eval()
    samples = list(validation_rows(args.data, result["seq_len"], result["eval_rows"], result["split"],
                                   result.get("excluded", ())))
    digest = hashlib.sha256(b"".join(a.tobytes() for _, a in samples)).hexdigest()
    assert digest == result["valid_sha256"]
    batch = args.batch or result["micro_tokens"] // result["seq_len"]
    record = dict(weights_sha256=result["weights_sha256"], valid_sha256=digest,
                  split=result["split"], batch=batch, seed=result["seed"],
                  code=result["code"], scorer_sha256=file_sha256(__file__),
                  columns=["ce", "top1", "top5"], depth={})
    for key in ["full"] + (list(result.get("depth_sweep", {})) if args.sweep else []):
        reference = result["history"][-1] if key == "full" else result["depth_sweep"][key]
        measured = score(model, samples, batch, None if key == "full" else int(key))
        measured["ce_difference_after_reload"] = measured["ce"] - reference["ce"]
        if not args.batch and abs(measured["ce_difference_after_reload"]) > 1e-5:
            raise RuntimeError(f"{key} CE changed after export: {reference['ce']} → {measured['ce']}")
        record["depth"][key] = measured
        print(key, {k: v for k, v in measured.items() if isinstance(v, (float, int))}, flush=True)
        if args.contrast:
            measured["contrast"] = contrast(model, samples, min(batch, 16), None if key == "full" else int(key))
            print("paired context accuracy", measured["contrast"]["pair_accuracy"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(record, fh, allow_nan=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
