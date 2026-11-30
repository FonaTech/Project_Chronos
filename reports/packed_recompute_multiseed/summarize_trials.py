"""Verify all paired trials and build the public plotting data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = list(range(615, 625))
ARMS = ["v0.3.5", "v0.3.5-control", "v0.3.6", "v0.3.6-control"]
REVISIONS = {
    "0.3.5": "17f072641c319fbf2d649bffca0a1802777630de",
    "0.3.6": "9031690fe76c1df936093ee70b190dfa1980ea43",
}
METRICS = [
    "train_ce", "heldout_ce", "heldout_accuracy", "matched_accuracy",
    "extrapolation_ce", "extrapolation_accuracy",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def holdout_pairs(ids):
    groups = {}
    for i, row in enumerate(ids):
        boundary = int(np.flatnonzero(row == 0).item())
        groups.setdefault(tuple(row[boundary + 1:-2]), []).append(i)
    return np.asarray([group for group in groups.values() if len(group) == 2])


def clean_record(record):
    heldout, longer = record["heldout"], record["longer"]
    return {
        "step": record["step"],
        "train_ce": record["train_ce_recent"],
        "heldout_ce": heldout["ce"],
        "heldout_accuracy": heldout["correct"] / heldout["n"],
        "matched_accuracy": heldout["paired_queries_both_correct"] / heldout["paired_queries_n"],
        "extrapolation_ce": longer["ce"],
        "extrapolation_accuracy": longer["correct"] / longer["n"],
    }


def stats(values):
    vals = np.asarray(values, dtype=np.float64)
    return dict(mean=float(vals.mean()), sample_sd=float(vals.std(ddof=1)),
                min=float(vals.min()), max=float(vals.max()), per_seed=vals.tolist())


def compare(x, y):
    delta = np.asarray(x) - np.asarray(y)
    rng = np.random.default_rng(9041)
    choices = rng.integers(len(delta), size=(20000, len(delta)))
    interval = np.quantile(delta[choices].mean(axis=1), [0.025, 0.975])
    return dict(**stats(delta), bootstrap_95=interval.tolist(),
                positive=int((delta > 0).sum()), tied=int((delta == 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "measurements.json")
    args = parser.parse_args()
    base = args.input
    status = json.loads((base / "completion.json").read_text())
    assert status == {"seeds": SEEDS, "failures": []}, status
    data_hash = digest(base / "data.npz")
    with np.load(base / "data.npz") as d:
        assert d["batch_indices"].shape == (10000, 24)
        pairs = holdout_pairs(d["heldout_ids"])
        assert len(pairs) == 91
        truth = {split: d[f"{split}_labels"][:, -1] for split in ("heldout", "longer")}

    traces = {arm: [] for arm in ARMS}
    reference = None
    reference_steps = None
    for seed in SEEDS:
        trial = base / "trials" / f"seed-{seed}"
        init_hash = digest(trial / "initial.safetensors")
        for arm in ARMS:
            r = json.loads((trial / f"{arm}.json").read_text())
            version, mode = arm[1:6], "off" if arm.endswith("-control") else "on"
            assert r["version"] == version
            assert r["initialization_seed"] == seed and r["initial_weights_sha256"] == init_hash
            assert r["dataset_sha256"] == data_hash and r["updates"] == 10000
            assert r["batch_size"] == 24 and r["precision"] == "float32"
            config = dict(r["config"])
            assert config.pop("activation_checkpointing") == (mode == "on")
            condition = {field: r[field] for field in ("device", "mlx", "optimizer", "parameters", "precision")}
            condition["config"] = config
            if reference is None:
                reference = condition
            assert condition == reference
            steps = [p["step"] for p in r["history"]]
            if reference_steps is None:
                reference_steps = steps
            assert steps == reference_steps and sorted(set(steps)) == steps and steps[-1] == 10000
            end = r["history"][-1]
            for split, label in truth.items():
                guess = np.asarray(r["final_predictions"][split])
                assert guess.shape == label.shape and len(guess) == end[split]["n"] == 1024
                assert int((guess == label).sum()) == end[split]["correct"]
            matches = np.asarray(r["final_predictions"]["heldout"]) == truth["heldout"]
            assert int(np.all(matches[pairs], axis=1).sum()) == end["heldout"]["paired_queries_both_correct"]
            compact = [clean_record(p) for p in r["history"]]
            assert all(np.isfinite(x) for p in compact for x in p.values() if x is not None)
            traces[arm].append({"seed": seed, "initial_weights_sha256": init_hash,
                                "history": compact, "gradient_probe": r["gradient_probe"]})
    assert len({t["initial_weights_sha256"] for t in traces[ARMS[0]]}) == len(SEEDS)
    endpoint = {
        arm: {metric: stats([t["history"][-1][metric] for t in runs]) for metric in METRICS}
        for arm, runs in traces.items()
    }
    contrasts = [
        ("0.3.6 on minus 0.3.5 on", "v0.3.6", "v0.3.5"),
        ("0.3.5 off minus 0.3.5 on", "v0.3.5-control", "v0.3.5"),
        ("0.3.6 on minus 0.3.6 off", "v0.3.6", "v0.3.6-control"),
        ("0.3.6 off minus 0.3.5 off", "v0.3.6-control", "v0.3.5-control"),
    ]
    paired = {label: {
        key: compare(endpoint[a][key]["per_seed"], endpoint[b][key]["per_seed"])
        for key in ("heldout_accuracy", "matched_accuracy", "extrapolation_accuracy")
    } for label, a, b in contrasts}
    public = {
        "evidence": "measured on synthetic data",
        "seeds": SEEDS,
        "source_revisions": REVISIONS,
        "condition": reference,
        "data_sha256": data_hash,
        "validation_counts": {"heldout": 1024, "matched_documents": len(pairs), "extrapolation": 1024},
        "sample_windows": "Training cross-entropy at a checkpoint averages all updates since the preceding checkpoint.",
        "trials": traces,
        "endpoint": endpoint,
        "paired": paired,
    }
    args.output.write_text(json.dumps(public, indent=2) + "\n")
    for arm, row in endpoint.items():
        print(arm, *(f"{metric}={v['mean']:.6g} ± {v['sample_sd']:.6g}" for metric, v in row.items()))
    for label, contrast in paired.items():
        print(label, contrast["heldout_accuracy"])


if __name__ == "__main__":
    main()
