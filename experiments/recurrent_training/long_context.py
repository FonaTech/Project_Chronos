"""Whole-window CE and paired truncations on audited, contiguous documents.

The truncation test takes the longest separator-free span in each window,
breaking ties by earliest position. For each available prefix length, it
predicts the SAME final suffix of that span. Each comparison uses only the
windows that support both lengths. It is not a retrieval benchmark.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .score import predictions, quality
    from .train import ROOT, validation_rows, verify_audit
else:
    from score import predictions, quality
    from train import ROOT, validation_rows, verify_audit


def clean_span(row, delimiter=0):
    """Longest uninterrupted interval [start, stop), excluding separators."""
    stops = np.r_[-1, np.flatnonzero(row == delimiter), len(row)]
    j = int(np.argmax(np.diff(stops)))
    return int(stops[j] + 1), int(stops[j + 1])


def cases(samples, histories, suffix):
    if suffix <= 0 or not histories or min(histories) < 1 or len(set(histories)) != len(histories):
        raise ValueError("need distinct positive history lengths and a positive suffix")
    groups = {}
    for history in sorted(histories):
        rows, ids = [], []
        for source, batch in samples:
            for i, row in enumerate(batch):
                start, stop = clean_span(row)
                if stop - start >= history + suffix:
                    rows.append(row[stop - history - suffix:stop])
                    ids.append((source, i))
        if rows:
            groups[history] = (ids, np.stack(rows))
    return groups


def metrics(model, rows, suffix, batch, depth, *, packed=False):
    import mlx.core as mx
    from chronos.mlx.training.trainer import _with_document_segments
    chunks = []
    for start in range(0, len(rows), batch):
        inputs = mx.array(rows[start:start+batch, :-1], dtype=mx.int32)
        targets = mx.array(rows[start:start+batch, -suffix:], dtype=mx.int32)
        kwargs = {}
        if packed:
            _with_document_segments(model.config, inputs, kwargs)
        h, _, _ = model(inputs, return_hidden=True, recurrent_depth=depth, **kwargs)
        # The output at history-1 predicts the first suffix token.
        output = predictions(h[:, -suffix:], model.head_weight(), targets, 512)
        if not np.isfinite(output).all():
            raise ValueError("non-finite predictions")
        chunks.append(output)
    return np.concatenate(chunks)


def truncations(groups, values, suffix):
    """Positive gain means the longer prefix reduced the conditional loss."""
    results = {}
    for short in groups:
        pos = {k: j for j, k in enumerate(groups[short][0])}
        for long, (ids, rows) in groups.items():
            if long <= short:
                continue
            common = [pos[k] for k in ids]
            if not np.array_equal(groups[short][1][common], rows[:, -short-suffix:]):
                raise ValueError("history or prediction targets changed")
            ref, test = values[short][common], values[long]
            delta = (ref[:, :, 0].astype(np.float64) - test[:, :, 0]).mean(axis=1)
            results[f"{short}_to_{long}"] = dict(
                windows=len(ids), sources=dict(collections.Counter(name for name, i in ids)),
                shorter=quality(ref), longer=quality(test), gain=float(delta.mean()),
                win_fraction=float(((delta > 0) + .5 * (delta == 0)).mean()),
                window_gains=delta.tolist())
    return results


def evaluate(model, samples, args, depth=None):
    seq, suffix = args.seq, args.suffix
    if not model.config.document_masking:
        raise ValueError("the packed-window test requires document masking")
    complete = {}
    for source, rows in samples:
        scores = metrics(model, rows, seq, args.batch, depth, packed=True)
        complete[source] = scores.mean(axis=1, dtype=np.float64).tolist()
    all_rows = np.asarray(list(complete.values())).reshape(-1, 3)
    ce, top1, top5 = all_rows.mean(axis=0).tolist()
    packed = dict(tokens=len(all_rows)*seq, ce=ce, ppl=math.exp(ce), top1=top1, top5=top5,
                  windows=complete)
    groups = cases(samples, args.histories, suffix)
    if len(groups) < 2:
        raise ValueError("too few long documents")
    summaries, values = {}, {}
    for length, (ids, rows) in groups.items():
        out = metrics(model, rows, suffix, args.batch, depth)
        values[length] = out
        summaries[length] = dict(windows=ids, data_sha256=hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest(),
                                 metrics=out.mean(axis=1, dtype=np.float64).tolist())
    return dict(packed=packed, continuations=summaries, truncations=truncations(groups, values, suffix))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    for key in ("run", "data", "audit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--histories", nargs="+", type=int, default=[128, 512, 1024, 2048, 3969])
    p.add_argument("--suffix", type=int, default=128)
    p.add_argument("--shallow", action="store_true")
    args = p.parse_args()
    if args.batch < 1 or max(args.histories) + args.suffix > args.seq + 1:
        p.error("invalid batch size or history too long")
    sys.path.insert(0, str(args.source.resolve()))
    import mlx.core as mx
    from chronos.config_schema import file_sha256
    from chronos.mlx.training.telemetry import code_fingerprint
    from chronos.mlx.training.trainer import _load_mlx_from_checkpoint
    from chronos.model.checkpoint import chronos_config_from_checkpoint

    mx.set_cache_limit(1 << 30)
    meta = json.loads((args.run / "results.json").read_text())
    checkpoint = args.run / "chronos_pretrain.pth"
    if meta["code"] != code_fingerprint()["sha256"] or meta["weights_sha256"] != file_sha256(str(checkpoint)):
        raise ValueError("load the original implementation and weights")
    audit = json.loads(args.audit.read_text())
    verify_audit(args.data, audit)
    if meta["tokenizer_sha256"] != audit["checked"]["tokenizer/tokenizer.json"]:
        raise ValueError("inconsistent tokenization")
    cfg, _ = chronos_config_from_checkpoint(str(checkpoint))
    if cfg.max_position_embeddings < args.seq:
        raise ValueError("sequence exceeds pretraining configuration")
    model = _load_mlx_from_checkpoint(cfg, str(checkpoint), "bfloat16")
    model.eval()
    section = audit["tests"][str(args.seq)]
    remove = section["matching_train"] + section["confirm_also_in_dev"]
    split = meta["split"]
    samples = list(validation_rows(args.data, args.seq, section[split], split, remove))
    digest = hashlib.sha256(b"".join(r.astype("<i4").tobytes() for _, r in samples)).hexdigest()
    result = dict(code=meta["code"], weights_sha256=meta["weights_sha256"], seed=meta["seed"],
                  seq=args.seq, split=split, audit_sha256=file_sha256(str(args.audit)), data_sha256=digest,
                  columns=["ce", "top1", "top5"], batch=args.batch, suffix=args.suffix,
                  runner_sha256=file_sha256(__file__), scorer_sha256=file_sha256(str(Path(__file__).with_name("score.py"))),
                  depth={})
    for d in (None, 1) if args.shallow and cfg.recurrent_enabled else (None,):
        observed = evaluate(model, samples, args, d)
        result["depth"][str(d or "full")] = observed
        print("depth", d, "packed CE", observed["packed"]["ce"], "gains",
              {k: v["gain"] for k, v in observed["truncations"].items()}, flush=True)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
