"""Paired resampling for continuation runs. No original prompts or text required."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .compare import compare, require
else:
    from compare import compare, require


def read(pretrain, sft):
    parent = json.loads((pretrain / "results.json").read_text())
    run = json.loads((sft / "results.json").read_text())
    path = sft / "transfer.json"
    if not path.is_file():
        path = sft.with_name(sft.name + "_transfer.json")
    score = json.loads(path.read_text())
    require(run["seed"] == parent["seed"] == score["seed"], "seed mismatch")
    require(run["params"] == parent["params"], "parameter count changed at phase boundary")
    require(parent["resume_sha256"] == run["pretrain_state"]
            and parent["weights_sha256"] == run["pretrain_weights"], "wrong pretraining checkpoint")
    require(run["weights_sha256"] == score["weights"], "scored another checkpoint")
    require(run["audit_sha256"] == score["audit_sha256"], "test set changed")
    require(run["runner_sha256"] == score["runner_sha256"], "script changed")
    require(run["adam_step"] == parent["steps"] + run["steps"], "optimizer clock changed")
    require(run["tokens"] == run["steps"] * run["phase"]["tokens_per_step"], "budget changed")
    steps = (sft / "steps.sha256").read_bytes()
    require(len(steps.splitlines()) == run["steps"]
            and hashlib.sha256(steps).hexdigest() == run["step_log_sha256"], "SFT input log changed")
    require(run["compile"]["eager"] == 0, "unexpected fallback")
    return run, score


def batches(rows, draws):
    """Chunk the paired draws so the sampler uses bounded memory."""
    rng = np.random.default_rng(20261213)
    for start in range(0, draws, 128):
        yield rng.integers(rows, size=(min(draws - start, 128), rows))


def describe(scores):
    ce, one, five = map(float, scores)
    return dict(ce=ce, ppl=math.exp(ce), top1=one, top5=five)


def change(scores):
    ce, one, five = map(float, scores)
    return dict(ce=ce, ppl_change_percent=100 * math.expm1(ce), top1_pp=100 * one, top5_pp=100 * five)


def teacher(pairs, draws):
    records = [item for pair in pairs for item in pair]
    first = records[0]
    for d in records:
        for key in ("data_sha256", "records", "tokens", "columns"):
            require(d[key] == first[key], f"validation mismatch in {key}")
    data = np.asarray([d["totals"] for d in records], np.float64)
    require(data.shape == (len(records), first["records"], 4), "inconsistent test length")
    counts = data[0, :, 0]
    require(first["tokens"] == counts.sum() and (counts > 0).all()
            and (data[:, :, 0] == counts).all(), "different target counts")
    require(np.isfinite(data).all() and (data >= 0).all() and (data[:, :, 2] <= data[:, :, 3]).all()
            and (data[:, :, 3] <= counts).all(), "invalid per-record statistics")
    values = data[..., 1:].reshape(len(pairs), 2, len(counts), 3)
    scores = values.sum(axis=2) / counts.sum()
    require(np.allclose(scores.reshape(-1, 3), [[d[k] for k in ("ce", "top1", "top5")] for d in records],
                        atol=1e-9, rtol=0), "totals do not match")
    # Resample whole records and recompute token-weighted means within each draw.
    delta = (values[:, 1] - values[:, 0]).mean(axis=0)
    boot = np.concatenate([delta[idx].sum(axis=1) / counts[idx].sum(axis=1, keepdims=True)
                           for idx in batches(len(counts), draws)])
    a, b = scores.mean(axis=0)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return dict(records=first["records"], tokens=first["tokens"], data_sha256=first["data_sha256"],
                reference=describe(a), candidate=describe(b), mean=change(b-a),
                low_95=change(lo), high_95=change(hi), by_seed=[change(y-x) for x, y in scores])


def generation(pairs, draws):
    """BLEU and chrF are corpus metrics. Sum the sampled statistics before scoring."""
    import sacrebleu
    rows = [item for pair in pairs for item in pair]
    n = rows[0]["samples"]
    require(all(d["samples"] == n and d["sacrebleu"] == sacrebleu.__version__ for d in rows),
            "generation sample count or SacreBLEU version changed")
    out = dict(samples=n, sacrebleu=sacrebleu.__version__)
    for key, metric in (("bleu_zh", sacrebleu.metrics.BLEU(tokenize="zh")), ("chrf", sacrebleu.metrics.CHRF())):
        stats = [d["statistics"][key] for d in rows]
        require(len({s["signature"] for s in stats}) == 1, "metric signature changed")
        table = np.asarray([s["records"] for s in stats], dtype=np.int64)
        require(table.ndim == 3 and table.shape[1] == n and (table >= 0).all(), "invalid metric statistics")

        def score(total):
            return metric._compute_score_from_stats(total.tolist()).score

        fitted = np.asarray([score(v) for v in table.sum(axis=1)])
        require(np.allclose(fitted, [d[key] for d in rows], atol=1e-9, rtol=0), "metric replay mismatch")
        boot = []
        for idx in batches(n, draws):
            freq = np.stack([np.bincount(sample, minlength=n) for sample in idx])
            scores = np.array([[score(x) for x in freq @ records] for records in table])
            boot.extend((scores[1::2] - scores[::2]).mean(axis=0))
        low, high = np.quantile(boot, [.025, .975])
        a, b = fitted.reshape(-1, 2).mean(axis=0)
        out[key] = dict(signature=stats[0]["signature"], reference=a, candidate=b, mean=b-a,
                        low_95=float(low), high_95=float(high),
                        by_seed=(fitted[1::2] - fitted[::2]).tolist())
    return out


def compare_transfer(pairs, allow_dt=False, draws=10000):
    parents = compare([(x, y) for x, _, y, _ in pairs], allow_dt=allow_dt)
    tests = []
    runs = []
    for pre_a, sft_a, pre_b, sft_b in pairs:
        a, left = read(pre_a, sft_a)
        b, right = read(pre_b, sft_b)
        for key in ("seed", "audit_sha256", "phase", "sampler_sha256", "runner_sha256", "steps",
                    "step_log_sha256", "tokens", "targets", "adam_step"):
            require(a[key] == b[key], f"unmatched SFT {key}")
        if runs:
            for key in ("phase", "steps", "tokens", "audit_sha256", "sampler_sha256", "runner_sha256"):
                require(a[key] == runs[0]["reference"][key], f"cross-seed mismatch in {key}")
        require(("generation" in left) == ("generation" in right), "unpaired generation")
        runs.append(dict(reference=a, candidate=b))
        tests.append((left, right))
    result = dict(pretrain=parents["candidate_minus_reference"], pairs=runs, draws=draws,
                  scope="paired records, conditional on the fitted models")
    for kind in ("sft", "flores"):
        result[kind] = teacher([(a[kind], b[kind]) for a, b in tests], draws)
    generated = [(a["generation"], b["generation"]) for a, b in tests if "generation" in a]
    if generated:
        require(len(generated) == len(tests), "generation missing for some seeds")
        result["generation"] = generation(generated, draws)
        result["decodes"] = [[{k:v for k,v in d.items() if k != "statistics"} for d in pair] for pair in generated]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", type=Path, nargs=4, action="append", required=True,
                   metavar=("OLD_PRE", "OLD_SFT", "NEW_PRE", "NEW_SFT"))
    p.add_argument("--allow-dt", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = compare_transfer(args.pair, args.allow_dt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(results, stream, allow_nan=False, indent=2)
        stream.write("\n")
    for key in ("sft", "flores", "generation"):
        if key in results:
            print(key, results[key].get("mean", results[key]))


if __name__ == "__main__":
    main()
