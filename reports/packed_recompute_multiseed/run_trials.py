"""Run a paired, 10-seed MLX diagnostic with four version and recomputation arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ARMS = (("0.3.5", "block"), ("0.3.6", "block"), ("0.3.6", "off"), ("0.3.5", "off"))
TRIAL_SEEDS = tuple(range(615, 625))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token(key):
    version, mode = key
    return f"v{version}" + ("-control" if mode == "off" else "")


def call(command, path, env):
    print(f"START {path.parent.name}/{path.stem}", flush=True)
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as log:
        log.write(f"\nStarting GPU worker, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.flush()
        out = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
    print(f"EXIT  {path.parent.name}/{path.stem} code={out.returncode} wall_seconds={time.monotonic()-started:.1f}", flush=True)
    return out.returncode


def trial(seed, args, data_hash, env):
    out = args.results / "trials" / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    batch = out / "data.npz"
    if not batch.is_file():
        batch.symlink_to(args.dataset.resolve())
    assert digest(batch) == data_hash
    base = [sys.executable, "-u", str(HERE / "diagnose.py"), "--output", str(out),
            "--seed", str(seed), "--steps", "10000"]
    code = {"0.3.5": args.old, "0.3.6": args.new}
    initial = out / "initial.safetensors"
    if not initial.is_file():
        warm = base + ["--source", str(code["0.3.5"]), "--version", "0.3.5", "--init-only"]
        if call(warm, out / "init.log", env):
            return [(seed, "initialization failed")]
    start_hash = digest(initial)

    # Rotate assignment order across paired seeds.
    start = (seed - TRIAL_SEEDS[0]) % len(ARMS)
    ordered = ARMS[start:] + ARMS[:start]
    failures = []
    for arm in ordered:
        version, mode = arm
        label = token(arm)
        p = out / f"{label}.json"
        final = out / f"{label}-final.safetensors"
        if p.is_file() and final.is_file() and json.loads(p.read_text())["history"][-1]["step"] == 10000:
            print(f"KEEP  seed-{seed}/{label}", flush=True)
        else:
            command = base + ["--source", str(code[version]), "--version", version, "--recompute", mode]
            if call(command, out / f"{label}.log", env):
                failures.append((seed, label))
                continue
        r = json.loads(p.read_text())
        assert r["history"][-1]["step"] == r["updates"] == 10000
        assert r["initial_weights_sha256"] == start_hash and r["dataset_sha256"] == data_hash
        assert r["initialization_seed"] == seed and r["version"] == version
        assert r["config"]["activation_checkpointing"] == (mode == "block")
        end = r["history"][-1]
        print(f"DONE  seed-{seed}/{label} heldout={end['heldout']['accuracy']:.4f} "
              f"extrap={end['longer']['accuracy']:.4f}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=HERE)
    parser.add_argument("--dataset", type=Path, default=HERE / "data.npz")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    settings = dict(os.environ, MLX_ENABLE_TF32="0", PYTHONDONTWRITEBYTECODE="1")
    data_hash = digest(args.dataset)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(trial, s, args, data_hash, settings): s for s in TRIAL_SEEDS}
        for future in as_completed(futures):
            try:
                errors.extend(future.result())
            except Exception as exc:
                errors.append((futures[future], repr(exc)))
    (args.results / "completion.json").write_text(json.dumps({"seeds": TRIAL_SEEDS, "failures": errors},
                                                            indent=2) + "\n")
    if errors:
        raise SystemExit(f"Incomplete trials: {errors}")


if __name__ == "__main__":
    main()
