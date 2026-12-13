"""Run a frozen comparison in isolated processes. Each invocation runs one stage.

A plan specifies the optimizer budget, arms and seed order. The data, reference
checkout and result directory are external. Training never reads another arm's
scores. A completed run can be reused, but an incomplete one is never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("train", "score", "compare", "long", "sft", "transfer", "compare-transfer")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_plan(path):
    plan = json.loads(path.read_text())
    seeds, arms = plan["seeds"], plan["arms"]
    if not seeds or len(seeds) != len(set(seeds)) or not all(type(i) is int and i >= 0 for i in seeds):
        raise ValueError("expected a list of unique nonnegative training seeds")
    if not arms or not all(re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in arms):
        raise ValueError("arm names must be simple identifiers")
    if ("steps" in plan) == ("wall_seconds" in plan):
        raise ValueError("specify one budget, steps or wall_seconds")
    for key in ("seq", "tokens", "micro", "steps", "wall_seconds", "eval_rows"):
        if key in plan and (type(plan[key]) is not int or plan[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if plan["tokens"] % plan["micro"] or plan["micro"] % plan["seq"]:
        raise ValueError("expected whole microbatches and sequences")
    for arm in arms.values():
        if arm["source"] not in ("reference", "candidate", "package"):
            raise ValueError("unknown source checkout")
        if not 0 < arm["lr"] < 1:
            raise ValueError("invalid learning rate")
    for pair in plan.get("comparisons", []):
        if pair["left"] not in arms or pair["right"] not in arms:
            raise ValueError("unknown comparison arm")
    if set(plan.get("sft", {}).get("arms", ())) - set(arms):
        raise ValueError("unknown continuation arm")
    if plan.get("sft") and (not plan.get("save_state") or not plan.get("steps")):
        raise ValueError("SFT requires fixed pretraining steps and the final optimizer state")
    return plan


def runs(plan):
    # Rotate arm order between seeds so no single model always runs first.
    names = list(plan["arms"])
    for i, seed in enumerate(plan["seeds"]):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            yield seed, name, plan["arms"][name]


def train_args(plan, seed, arm, audit):
    args = ["--seed", seed, "--seq", plan["seq"], "--tokens", plan["tokens"],
            "--micro", plan["micro"], "--lr", arm["lr"], "--warmup", plan["warmup"],
            "--override", json.dumps(arm.get("settings", {}), sort_keys=True),
            "--matched-data", "--sweep", "--split", "confirm", "--audit", audit,
            "--eval-rows", plan.get("eval_rows", 128)]
    if plan.get("curriculum"):
        args += ["--curriculum"]
    if plan.get("save_state"):
        args += ["--save-state"]
    if "wall_seconds" in plan:
        args += ["--wall-seconds", plan["wall_seconds"]]
    else:
        args += ["--steps", plan["steps"]]
    return args


def artifact(out, name, seed, sft=False):
    return out / f"{name}_{seed}{'_sft' if sft else ''}"


def comparisons(plan, out, transfer=False):
    sft = set(plan.get("sft", {}).get("arms", ()))
    for pair in plan["comparisons"]:
        left, right = pair["left"], pair["right"]
        depth = str(pair.get("depth", "full"))
        if transfer and (not {left, right} <= sft or depth != "full"):
            continue
        name = left + ("" if depth == "full" else "_d" + depth) + "_vs_" + right
        if transfer:
            name += "_transfer"
        target = out / (name + ".json")
        args = ["--out", target]
        if pair.get("allow_dt"):
            args += ["--allow-dt"]
        if depth != "full":
            args += ["--reference-depth", int(depth)]
        if "wall_seconds" in plan:
            if transfer:
                raise ValueError("matched SFT comparisons require equal pretraining steps")
            args += ["--wall-tolerance", plan.get("wall_tolerance", .01)]
        for seed in plan["seeds"]:
            args += ["--pair"]
            for arm in (left, right):
                args += [artifact(out, arm, seed)]
                if transfer:
                    args += [artifact(out, arm, seed, True)]
        yield target, args


def completed(folder, train, save_state):
    if not folder.exists():
        return False
    results = folder / "results.json"
    meta = json.loads(results.read_text()) if results.is_file() else {}
    weight = folder / ("chronos_pretrain.pth" if train else "chronos_sft.pth")
    ok = (not train or "depth_sweep" in meta) and bool(meta.get("weights_sha256"))
    ok = ok and digest(weight) == meta["weights_sha256"]
    ok = ok and digest(folder / "steps.sha256") == meta["step_log_sha256"]
    if ok and save_state:
        ok = digest(folder / "checkpoints/latest.state.pkl") == meta.get("resume_sha256")
    if not ok:
        raise ValueError(f"incomplete or changed result, preserving {folder}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    for name in ("plan", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("data", "audit", "long-audit", "transfer-audit", "reference", "package"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--candidate", type=Path, default=ROOT)
    p.add_argument("--arm", action="append", help="Only run this arm, repeat for several")
    p.add_argument("--seed", action="append", type=int, help="Only run this seed")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    plan = load_plan(args.plan)
    out = args.out.resolve()
    config = (args.plan.resolve().parent / plan["config"]).resolve()
    if (set(args.arm or []) - set(plan["arms"])) or (set(args.seed or []) - set(plan["seeds"])):
        p.error("requested arm or seed is absent from the plan")
    if args.stage.startswith("compare") and (args.arm or args.seed):
        p.error("comparisons always include all registered seeds and arms")
    if not args.stage.startswith("compare") and not args.data:
        p.error("this stage needs --data")
    if args.stage == "train" and not args.audit:
        p.error("run audit_data.py and pass --audit")
    if args.stage == "long" and not args.long_audit:
        p.error("run audit_data.py for the long validation windows and pass --long-audit")
    if args.stage in ("sft", "transfer", "compare-transfer") and not plan.get("sft"):
        p.error("plan has no SFT phase")
    if args.stage in ("sft", "transfer") and not args.transfer_audit:
        p.error("run audit_transfer.py and pass --transfer-audit")

    if not args.dry_run:
        out.mkdir(exist_ok=True, parents=True)
        lock = out / "plan.json"
        signature = dict(plan=plan, config_sha256=digest(config), runner=digest(HERE / "train.py"),
                         sampler=digest(ROOT / "chronos/data/shards.py"))
        if lock.exists():
            if json.loads(lock.read_text()) != signature:
                raise ValueError("plan, recipe, training runner or sampler has changed")
        else:
            with lock.open("x") as stream:
                json.dump(signature, stream, indent=2, allow_nan=False)
                stream.write("\n")
        for name in ("audit", "long_audit", "transfer_audit"):
            path = getattr(args, name)
            if path is None:
                continue
            checksum = digest(path)
            lock = out / (name + ".sha256")
            if lock.exists():
                if lock.read_text().strip() != checksum:
                    raise ValueError(f"{name} changed")
            else:
                with lock.open("x") as stream:
                    stream.write(checksum + "\n")

    def execute(script, parameters, target):
        command = [sys.executable, "-u", str(HERE / script), *map(str, parameters)]
        if args.dry_run:
            print(shlex.join(command))
            return
        if target.is_file():
            json.loads(target.read_text())
            print("existing", target, flush=True)
            return
        log = target.with_name(target.name + ".log")
        print("running", script, target.name, flush=True)
        with log.open("a") as stream:
            subprocess.run(command, env=dict(os.environ, MLX_ENABLE_TF32="0"),
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        print("finished", target.name, flush=True)

    if args.stage.startswith("compare"):
        transfer = args.stage == "compare-transfer"
        for target, cmd in comparisons(plan, out, transfer):
            execute("compare_transfer.py" if transfer else "compare.py", cmd, target)
        return
    for seed, name, arm in runs(plan):
        if (args.seed and seed not in args.seed) or (args.arm and name not in args.arm):
            continue
        if args.stage in ("sft", "transfer") and name not in plan.get("sft", {}).get("arms", []):
            continue
        source = getattr(args, arm["source"])
        if source is None:
            p.error(f"arm {name} needs --{arm['source']}")
        if not args.dry_run and not (source / "chronos/mlx/model.py").is_file():
            p.error(f"missing model in {source}")
        common = ["--source", source.resolve(), "--data", args.data.resolve()]
        folder, sft = artifact(out, name, seed), artifact(out, name, seed, True)
        if args.stage == "train":
            if args.dry_run or not completed(folder, True, plan.get("save_state", False)):
                cmd = [*common, "--out", folder, "--config", config, *train_args(plan, seed, arm, args.audit)]
                execute("train.py", cmd, folder)
        elif args.stage == "score":
            target = folder / "score.json"
            execute("score.py", [*common, "--run", folder, "--sweep", "--contrast", "--out", target], target)
        elif args.stage == "long":
            target = folder / "long.json"
            cmd = [*common, "--run", folder, "--audit", args.long_audit, "--out", target]
            if name in plan.get("long_shallow", ()):
                cmd += ["--shallow"]
            execute("long_context.py", cmd, target)
        elif args.stage == "sft":
            if args.dry_run or not completed(sft, False, True):
                cmd = [*common, "--run", folder, "--out", sft, "--audit", args.transfer_audit,
                       "--steps", plan["sft"]["steps"], "--config", config]
                execute("transfer.py", cmd, sft)
        else:
            target = sft / "transfer.json"
            cmd = [*common, "--run", sft, "--evaluate", "--generate", "--out", target,
                   "--audit", args.transfer_audit]
            execute("transfer.py", cmd, target)


if __name__ == "__main__":
    main()
