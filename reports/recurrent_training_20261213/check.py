"""Verify the published development evidence without an accelerator or the corpus."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch at {label}")


def resolve(data, pointer):
    require(pointer.startswith("#/"), pointer)
    for part in pointer[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        data = data[int(key)] if isinstance(data, list) else data[key]
    return data


def verify(root=ROOT):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
    data = json.loads((root / "measurements.json").read_text())
    panels = json.loads((root / "figures/panel_data.json").read_text())["panels"]
    require([p["panel"] for p in panels] == "2a 2b 2c 3a 3b 3c 4a 4b".split(), "panels")
    for panel in panels:
        for point in panel["values"]:
            path = point["page"]
            require(point["source"] == "measurements.json", path)
            expected = resolve(data, path) * point["multiplier"]
            require(math.isfinite(expected) and expected == point["value"], path)
            kind = "estimated" if path.endswith("hypothetical_one_slot_per_call") else "measured"
            require(point["exp_or_sim"] == kind, path)
    for group in ("small", "medium", "memory"):
        c = data[group]["controls"]
        require(c["steps"] * c["tokens_per_step"] == c["train_tokens"], group)
        for name, arm in data[group]["arms"].items():
            for s in arm["trajectory"]:
                require(s["tokens"] == s["step"] * c["tokens_per_step"], name)
                require(math.isclose(math.exp(s["ce"]), s["ppl"], rel_tol=1e-6), name)
            require(arm["trajectory"][-1]["tokens"] == c["train_tokens"], name)
    small = data["small"]["arms"]
    require(
        len({small[n]["initial_sha256"] for n in ("a_base", "a_d1", "a_new")}) == 1,
        "initial weights",
    )
    for control, comparison in data["comparisons"].items():
        a, b = [small[key]["reloaded"]["ce"] for key in (control, "a_new")]
        require(math.isclose(b - a, comparison["mean"]["ce"], abs_tol=1e-6), control)
    memory = data["memory"]["arms"]
    for left, right in (("full", "full_rec"), ("g1", "g1_rec"), ("low", "disk")):
        require(
            memory["m7_" + left]["weights_sha256"] == memory["m7_" + right]["weights_sha256"], left
        )
    paging = data["paging"]
    require(
        len(paging) == 10 and len({r["data_sha256"] for r in paging.values()}) == 1, "decode inputs"
    )
    for name, r in paging.items():
        c, a = r["counts"], r["agreement"]
        model = next(k for k in ("a_new", "a_noeco", "a_hi", "p30_g2") if name.startswith(k))
        arms = data["medium"]["arms"] if model == "p30_g2" else small
        require(r["weights"] == arms[model]["weights_sha256"], name)
        require(r["code"] == data["numerics"]["candidate"]["code"], name)
        require(
            r["page_peak"] <= r["pages"]
            and r["page_peak"] * r["page_bytes"] == r["expert_bytes_peak"],
            name,
        )
        require(c["decode_first_hits"] / c["decode_first_total"] == r["first_use_hit_rate"], name)
        require(c["cache_hits"] / (c["cache_hits"] + c["cache_misses"]) == r["hit_rate"], name)
        require(r["uncached_pages"] and c["uncached_calls"] == c["page_materializations"], name)
        require(c["page_materializations"] * r["page_bytes"] == c["materialized_page_bytes"], name)
        require(a["max_abs"] == 0 and a["greedy_matches"] == a["total_predictions"] == 250, name)
        require(a["greedy_stream_identical"] and r["greedy_tokens"] == 120, name)
    for kv in data["kv"].values():
        require(kv["weights"] == paging["p30_g2"]["weights"], "cache checkpoint")
        for mode in kv["modes"].values():
            for length, entry in mode.items():
                sizes = entry["by_layer"]
                require(entry["slots"] == len(sizes) == kv["layers"] == 6, length)
                require(entry["bytes"] == sum(sizes), length)
                # The first two layers run up to seven additional times.
                total = sum(sizes) + 7 * sum(sizes[:2])
                require(
                    entry["maximum_calls"] == 20
                    and total == entry["hypothetical_one_slot_per_call"],
                    length,
                )
    return sum(len(p["values"]) for p in panels)


if __name__ == "__main__":
    print(f"Verified {verify()} plotted values, training controls, page counters and cache sizes.")
