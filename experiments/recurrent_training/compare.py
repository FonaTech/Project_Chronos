"""Verify paired optimizer streams and summarize rescored checkpoints.

The confidence intervals resample validation windows within each source,
using the same draw for every seed and model. They quantify window sampling
uncertainty conditional on the trained checkpoints. Seed effects are shown
separately. A wall-time comparison checks the common input prefix only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_run(path, depth="full"):
    meta = json.loads((path / "results.json").read_text())
    score = path / "score.json"
    if not score.is_file():
        score = path.with_name(path.name + "_score.json")
    quality = json.loads(score.read_text())
    require(meta["matched_data"], f"missing matched stream in {path}")
    if meta["split"] == "confirm":
        require(meta["audit_sha256"], f"missing contamination audit in {path}")
    for key in ("weights_sha256", "valid_sha256", "split", "seed"):
        require(meta[key] == quality[key], f"{path} score mismatch in {key}")
    if "code" in quality:
        require(quality["code"] == meta["code"], "inference code changed")
    meta["scorer_sha256"] = quality.get("scorer_sha256")
    require(quality["columns"] == ["ce", "top1", "top5"], "unknown score column order")
    d = quality["depth"][depth]
    require(abs(d["ce_difference_after_reload"]) <= 1e-5, f"checkpoint CE changed for {path}")
    steps = (path / "steps.sha256").read_bytes()
    require(hashlib.sha256(steps).hexdigest() == meta["step_log_sha256"], f"{path} step log changed")
    last = meta["history"][-1]
    hashes = steps.splitlines()
    require(all(len(h) == 64 and not h.strip(b"0123456789abcdef") for h in hashes),
            f"{path} invalid input digests")
    require(len(hashes) == meta["steps"] == last["step"], f"{path} incomplete run")
    if "steps_per_context" in meta:
        require(sum(meta["steps_per_context"].values()) == len(hashes), f"{path} context totals differ")
    require(last["tokens"] == len(hashes) * meta["tokens_per_step"], f"{path} token budget mismatch")
    require(meta["compile"]["eager"] == 0, f"unexpected eager fallback for {path}")
    sources = sorted(d["windows"])
    values = np.asarray([d["windows"][s] for s in sources], dtype=np.float64)
    require(values.shape == (len(sources), meta["kept_rows_per_source"], 3), "unbalanced evaluation windows")
    require(values.size // 3 * meta["seq_len"] == d["tokens"], "inconsistent token count")
    require(np.isfinite(values).all(), "nonfinite scores")
    require((values[..., 0] >= 0).all() and (values[..., 1] >= 0).all()
            and (values[..., 1] <= values[..., 2]).all() and (values[..., 2] <= 1).all(), "invalid scores")
    require(np.allclose(values.mean(axis=(0, 1)), [d[k] for k in quality["columns"]], atol=1e-6, rtol=0),
            f"scores disagree with window means for {path}")
    return meta, d, sources, values, hashes


def summary(meta, d):
    last = meta["history"][-1]
    context = {k: v for k, v in d.get("contrast", {}).items() if k != "by_source"}
    return dict(seed=meta["seed"], weights=meta["weights_sha256"], initial=meta["initial_sha256"],
                data=last["data_sha256"], step_log=meta["step_log_sha256"], code=meta["code"],
                steps=last["step"], tokens=last["tokens"], learning_rate=meta["peak_lr"],
                train_seconds=meta.get("training_wall_seconds", last["train_seconds"]),
                train_tokens_per_second=last["tokens"] / meta.get("training_wall_seconds", last["train_seconds"]),
                peak_mlx_bytes=meta["peak_mlx_bytes"], effective_dt=last["effective_dt"],
                peak_through_training_bytes=meta.get("peak_through_training_bytes"),
                os_training=meta.get("os_training"),
                contrast=context, **{k: v for k, v in d.items() if k not in ("windows", "routes", "tokens", "contrast")},
                routes={k: v for k, v in d["routes"].items() if k != "counts"})


def aggregate(records):
    cols = ("ce", "top1", "top5", "train_seconds", "train_tokens_per_second", "executed_blocks", "mean_depth")
    means = {k: float(np.mean([r[k] for r in records])) for k in cols}
    means["ppl"] = math.exp(means["ce"])
    return means


def paired_stats(deltas, sources, draws=10000):
    # [seeds, sources, windows, metrics]. Averaging seeds first makes
    # repeated measurements of a validation window one resampling unit.
    delta = np.asarray(deltas, np.float64).mean(axis=0)
    rng = np.random.default_rng(20261213)
    boot = np.zeros((draws, 3), np.float64)
    for group in delta:
        for offset in range(0, draws, 512):
            part = boot[offset:offset + 512]
            idx = rng.integers(len(group), size=(len(part), len(group)))
            part += group[idx].mean(axis=1) / len(delta)
    def describe(values):
        ce, top1, top5 = map(float, values)
        return dict(ce=ce, ppl_change_percent=100 * math.expm1(ce), top1_pp=100 * top1, top5_pp=100 * top5)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return dict(mean=describe(delta.mean(axis=(0, 1))), low_95=describe(lo), high_95=describe(hi),
                by_seed=[describe(x.mean(axis=(0, 1))) for x in deltas],
                by_source={k: describe(v.mean(axis=0)) for k, v in zip(sources, delta)},
                draws=draws, scope="paired windows within source, conditional on the fitted models")


def context_stats(pairs, sources, draws=10000):
    """Resample the reciprocal swaps together. All seeds see the same pairs."""
    controls, scores = None, []
    for pair in pairs:
        arms = []
        for d in pair:
            key = tuple(d[k] for k in ("prefix", "continuation", "fixed_tail", "data_sha256"))
            controls = key if controls is None else controls
            require(key == controls, "paired contexts changed")
            arr = np.array([d["by_source"][s]["pair_gains"] for s in sources])
            require(arr.ndim == 2 and arr.size == d["pairs"] and np.isfinite(arr).all(), "invalid context scores")
            require(abs(arr.mean() - d["mean_gain"]) <= 1e-8, "inconsistent context mean")
            arms.append(np.stack((arr, (arr > 0) + .5 * (arr == 0)), axis=-1))
        scores.append(arms)
    values = np.asarray(scores, np.float64).mean(axis=0)
    delta = values[1] - values[0]
    rng = np.random.default_rng(20261213)
    boot = np.zeros((draws, 2))
    for group in delta:
        idx = rng.integers(len(group), size=(draws, len(group)))
        boot += group[idx].mean(axis=1) / len(delta)
    def describe(v):
        return dict(mean_gain=float(v[0]), pair_accuracy=float(v[1]))
    lower, upper = np.quantile(boot, [.025, .975], axis=0)
    return dict(pairs_per_source=delta.shape[1], draws=draws, reference=describe(values[0].mean(axis=(0, 1))),
                candidate=describe(values[1].mean(axis=(0, 1))), mean=describe(delta.mean(axis=(0, 1))),
                low_95=describe(lower), high_95=describe(upper))


def compare(pairs, *, wall_tolerance=None, allow_dt=False, reference_depth="full"):
    fields = ("seed", "seq_len", "tokens_per_step", "micro_tokens", "warmup", "split", "valid_sha256",
              "sampler_sha256", "tokenizer_sha256", "device", "mlx", "torch", "tf32_env", "curriculum",
              "audit_sha256", "runner_sha256", "scorer_sha256", "hash_format")
    require(pairs, "at least one paired run is required")
    seen, deltas, records, common = set(), [], [], None
    contexts = []
    for left, right in pairs:
        a, da, names, va, ha = read_run(left, reference_depth)
        b, db, names_b, vb, hb = read_run(right)
        require(a["seed"] not in seen, "duplicate seed")
        seen.add(a["seed"])
        require(names == names_b, "validation sources changed")
        require(da.get("contrast", {}).get("data_sha256") == db.get("contrast", {}).get("data_sha256"),
                "paired contexts changed")
        if "contrast" in da:
            contexts.append((da["contrast"], db["contrast"]))
        for k in fields:
            require(a[k] == b[k], f"{left} vs {right} mismatch in {k}")
        require(a["params"]["total"] == b["params"]["total"], "parameter counts differ")
        key = "initial_excluding_dt_sha256" if allow_dt else "initial_sha256"
        require(a[key] == b[key], f"initial model tensors differ in {key}")
        matched = min(len(ha), len(hb))
        for index, (x, y) in enumerate(zip(ha, hb), 1):
            require(x == y, f"optimizer step {index} sees different inputs")
        la, lb = a["history"][-1], b["history"][-1]
        ratio = b.get("training_wall_seconds", lb["train_seconds"]) / a.get("training_wall_seconds", la["train_seconds"])
        if wall_tolerance is None:
            require(a.get("budget_seconds") is None and b.get("budget_seconds") is None,
                    "time-based runs require --wall-tolerance")
            require(a["steps_per_context"] == b["steps_per_context"], "context schedules differ")
            require(len(ha) == len(hb) and la["data_sha256"] == lb["data_sha256"], "training budgets differ")
        else:
            require(a.get("budget_seconds") == b.get("budget_seconds") and a.get("budget_seconds"),
                    "equal wall time requires matching time-based schedules")
            for run in (a, b):
                require(1.0 <= run["training_wall_seconds"] / run["budget_seconds"] <= 1 + wall_tolerance,
                        "training duration outside tolerance of the registered budget")
            require(abs(ratio - 1) <= wall_tolerance, f"training time ratio {ratio:.5f} outside tolerance")
        spec = {k: a[k] for k in fields if k != "seed"}
        spec.update(parameters=a["params"]["total"], valid_tokens=da["tokens"], sources=names)
        for label, run in (("reference", a), ("candidate", b)):
            spec[label + "_settings"] = dict(code=run["code"], peak_lr=run["peak_lr"],
                    steps=run["steps"] if wall_tolerance is None else None,
                    seconds=run.get("budget_seconds"), config=run.get("config"))
        if common is None:
            common = spec
        require(common == spec, "cross-seed trial conditions differ")
        deltas.append(vb - va)
        records.append(dict(seed=a["seed"], matched_steps=matched, time_ratio=ratio,
                            reference=summary(a, da), candidate=summary(b, db)))
    require(not contexts or len(contexts) == len(pairs), "incomplete context test")
    return dict(conditions=common, reference_depth=reference_depth, wall_tolerance=wall_tolerance,
                context=context_stats(contexts, common["sources"]) if contexts else None,
                init_comparison="except dt" if allow_dt else "all tensors", pairs=records,
                reference=aggregate([r["reference"] for r in records]),
                candidate=aggregate([r["candidate"] for r in records]),
                candidate_minus_reference=paired_stats(deltas, common["sources"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True, metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--reference-depth", default="full")
    parser.add_argument("--wall-tolerance", type=float, help="Relative train-time tolerance in place of equal steps")
    parser.add_argument("--allow-dt", action="store_true", help="Allow differing controller step initializations")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    record = compare(args.pair, wall_tolerance=args.wall_tolerance, allow_dt=args.allow_dt,
                     reference_depth=args.reference_depth)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(record["candidate_minus_reference"]["mean"])


if __name__ == "__main__":
    main()
