"""Extract the 0.3.7 report from development logs without publishing corpus text or file paths.

Use the original run IDs from the report. A new experiment should use its own
IDs and manifest. No timing comparisons are made across concurrent processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPES = HERE.parents[1] / "experiments/recurrent_training"
SERIES = {
    "small": "a_base a_oldft a_new a_d1 a_noeco a_hi c_default f_full f_d1 f_g1 f_g2 f_g1eco",
    "medium": "b30_default b30_old3 b30_same b30_loop b30_g1 p30_g2",
    "memory": "m7_full m7_full_rec m7_g1 m7_g1_rec m7_low m7_disk",
}


def select(obj, keys):
    return {k: obj[k] for k in keys.split()}


def collect(root):
    records = {}

    def read(key):
        raw = (root / (key + ".json")).read_bytes()
        records[key] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    out = dict(
        evidence="measured",
        split="dev",
        comparison_unit="one fitted model per arm",
        reference="9031690fe76c1df936093ee70b190dfa1980ea43",
        artifacts_sha256=records,
    )
    for group, ids in SERIES.items():
        base = "baseline_30m.json" if group == "medium" else "baseline.json"
        spec = json.loads((RECIPES / base).read_text())
        defaults = spec.get("model_config", spec)
        arms = {}
        common = None
        for name in ids.split():
            r = read(name + "/results")
            cfg = read(name + "/run_spec")["model_config"]
            assert r["steps"] == r["history"][-1]["step"] and "depth_sweep" in r
            assert r["matched_data"] and r["split"] == "dev" and r["tf32_env"] == "0"
            digest = (root / name / "steps.sha256").read_bytes()
            assert hashlib.sha256(digest).hexdigest() == r["step_log_sha256"]
            assert len(digest.splitlines()) == r["steps"]
            assert r["history"][-1]["tokens"] == r["steps"] * r["tokens_per_step"]
            controls = select(
                r,
                "seed device mlx torch tf32_env tokenizer_sha256 seq_len steps steps_per_context "
                "tokens_per_step warmup valid_sha256 step_log_sha256 initial_excluding_dt_sha256",
            )
            controls.update(
                base=base,
                parameters=r["params"]["total"],
                train_tokens=r["history"][-1]["tokens"],
                dev_tokens=r["history"][-1]["valid_tokens"],
            )
            if common:
                assert common == controls, (
                    group,
                    name,
                    {k for k in common if common[k] != controls[k]},
                )
            common = controls
            item = select(
                r, "peak_lr micro_tokens code runner_sha256 initial_sha256 weights_sha256"
            )
            item["overrides"] = {k: v for k, v in cfg.items() if defaults.get(k) != v}
            item["calls_at_max_depth"] = r["params"]["virtual_layers"]
            item["trajectory"] = [select(s, "step tokens ce ppl") for s in r["history"]]
            item["ce_per_source"] = r["history"][-1]["sources"]
            item["truncated_ce"] = {k: v["ce"] for k, v in r["depth_sweep"].items()}
            for s in item["trajectory"]:
                assert math.isclose(math.exp(s["ce"]), s["ppl"], rel_tol=1e-6)
            if (root / (name + "_score.json")).is_file():
                score = read(name + "_score")
                assert all(
                    score[k] == r[k] for k in ("weights_sha256", "valid_sha256", "split", "seed")
                )
                if "code" in score:
                    assert score["code"] == r["code"]
                d = score["depth"]["full"]
                assert abs(d["ce"] - item["trajectory"][-1]["ce"]) < 1e-5
                item["reloaded"] = select(
                    d, "ce ppl top1 top5 kv_bytes kv_slots executed_blocks mean_depth"
                )
                item["routes"] = select(
                    d["routes"], "effective_experts most_used unused_ids inactive_pairs"
                )
            if group == "memory":
                item.update(
                    mlx_training_peak_bytes=r["peak_through_training_bytes"],
                    process=r["os_training"],
                )
            arms[name] = item
        out[group] = dict(controls=common, arms=arms)
    for left, right in (("full", "full_rec"), ("g1", "g1_rec"), ("low", "disk")):
        assert arms["m7_" + left]["weights_sha256"] == arms["m7_" + right]["weights_sha256"]
    out["comparisons"] = {}
    for ref in ("a_base", "a_oldft", "a_d1"):
        result = read("rel_" + ref + "_a_new")
        out["comparisons"][ref] = result["candidate_minus_reference"]
    out["paging"] = {}
    probes = [
        (name, name, "disk037_" + name + "-forecast")
        for name in ("a_noeco", "a_new", "a_hi", "p30_g2")
    ]
    probes.extend((f"p30_g2_{cap}", "p30_g2", f"cap{cap}_p30_g2-forecast") for cap in (5, 6, 8, 12))
    probes.extend(
        [
            ("a_new_prior", "a_new", "history037_a_new-forecast"),
            ("a_new_planned", "a_new", "prev037_a_new-planned"),
        ]
    )
    for key, name, source in probes:
        test = read(source)
        d = test["lazy"]
        check = test["comparison"]
        assert d["data_sha256"] == test["full"]["data_sha256"]
        assert (
            d["weights"]
            == out["medium" if name == "p30_g2" else "small"]["arms"][name]["weights_sha256"]
        )
        assert d["uncached_pages"] and d["options"]["paging"] == "expert"
        result = select(
            d,
            "code runner_sha256 data_sha256 device mlx weights pages dtype page_bytes num_experts sources split "
            "prefix rows decode decode_tokens page_peak expert_bytes_peak uncached_pages options "
            "hit_rate first_use_hit_rate logical_page_reads_per_token history_only",
        )
        counts = d["decode_totals"]
        assert counts["uncached_calls"] == counts["page_materializations"]
        assert d["first_use_hit_rate"] == counts["decode_first_hits"] / counts["decode_first_total"]
        result["counts"] = select(
            counts,
            "cache_hits cache_misses prediction_hits prediction_total sync_ssd_loads "
            "decode_first_hits decode_first_total decode_first_predicted page_materializations "
            "materialized_page_bytes os_disk_read_bytes uncached_calls uncached_file_bytes",
        )
        result["agreement"] = check
        result["greedy_tokens"] = d["greedy"]["tokens"]
        out["paging"][key] = result
    assert len({r["data_sha256"] for r in out["paging"].values()}) == 1
    out["numerics"] = read("math037")
    out["optimizer"] = read("vp7tf0")
    out["kv"] = {"bf16": read("kv037"), "fp32": read("kv037fp")}
    for r in out["kv"].values():
        assert r["weights"] == out["medium"]["arms"]["p30_g2"]["weights_sha256"]
    long_run = read("long_dev1")
    assert long_run["weights_sha256"] == out["medium"]["arms"]["b30_g1"]["weights_sha256"]
    out["long_dev"] = select(long_run, "data_sha256 audit_sha256 weights_sha256 seq suffix split")
    out["long_dev"]["truncations"] = long_run["depth"]["full"]["truncations"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    obj = collect(args.logs)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")
