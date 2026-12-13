"""Matched-budget MLX pretraining on Chronos shards. Run each arm in a fresh process."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

if __package__:
    from .footprint import snapshot, span
else:
    from footprint import snapshot, span

ROOT = Path(__file__).resolve().parents[2]


def validation_rows(data, seq, count, split, excluded=()):
    """Disjoint development and confirmation halves of each validation file."""
    from chronos.data.shards import manifest_dtype
    dtype = manifest_dtype(data / "shards")
    rng = np.random.default_rng(90210)
    files = sorted((data / "shards/pretrain/valid").glob("*.bin"))
    remove = {p.name: set() for p in files}
    for part, name, i in excluded:
        if part == split:
            if not 0 <= i < count:
                raise ValueError("excluded row out of range")
            remove[name].add(i)
    keep = count - max((len(v) for v in remove.values()), default=0)
    if keep <= 0:
        raise ValueError("no validation windows remain")
    for p in files:
        a = np.memmap(p, mode="r", dtype=dtype)
        width = seq + 1
        # Leave at least one context window between the two halves.
        blocks = a.size // (2 * width) - 1
        if not 0 < count <= blocks:
            raise ValueError(f"{p.name}: {count} rows requested, {blocks} available per split")
        indices = rng.choice(blocks, count, replace=False)
        if excluded:
            indices = np.delete(indices, sorted(remove[p.name]))[:keep]
        start = 0 if split == "dev" else a.size // 2 + width
        rows = a[start:start + width * blocks].reshape(blocks, width)[indices]
        yield p.name, rows.astype(np.int32)


def effective_steps(config, raw):
    minimum, maximum = config.recurrent_dt_min, config.recurrent_dt_max
    if getattr(config, "recurrent_dt_param", "clamp") == "sigmoid":
        return [minimum + (maximum - minimum) / (1 + math.exp(-v)) for v in raw]
    return [max(minimum, min(maximum, v)) for v in raw]


def verify_audit(data, audit):
    """Reject stale manifests and unexpected shards before a comparison."""
    from chronos.config_schema import file_sha256
    from chronos.data.shards import manifest_dtype
    if audit.get("dtype", "uint16") != np.dtype(manifest_dtype(data / "shards")).name:
        raise ValueError("token dtype changed since the audit")
    expected = audit["checked"]
    present = {str(p.relative_to(data)) for part in ("train", "valid")
               for p in (data / "shards/pretrain" / part).glob("*.bin")}
    if not present or not present <= expected.keys() or "tokenizer/tokenizer.json" not in expected:
        raise ValueError("unaudited training data, validation data or tokenizer")
    for name, digest in expected.items():
        path = (data / name).resolve()
        if not path.is_relative_to(data.resolve()) or not digest or file_sha256(str(path)) != digest:
            raise ValueError(f"file changed since the audit: {name}")


def evaluate(model, samples, batch, depth=None):
    import mlx.core as mx
    from chronos.mlx.training.trainer import lm_ce
    was_training = model.training
    model.eval()
    try:
        result, total, tokens = {}, 0.0, 0
        for source, rows in samples:
            source_loss = 0.0
            for off in range(0, len(rows), batch):
                buf = mx.array(rows[off:off + batch])
                ce, _, _ = lm_ce(model, buf[:, :-1], buf[:, 1:], aligned=True, recurrent_depth=depth)
                source_loss += float(ce.item()) * buf.shape[0] * (buf.shape[1] - 1)
            n = len(rows) * (rows.shape[1] - 1)
            total += source_loss
            tokens += n
            result[source] = source_loss / n
        return dict(ce=total / tokens, ppl=math.exp(total / tokens), valid_tokens=tokens, sources=result)
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing shards and tokenizer")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("baseline.json"))
    parser.add_argument("--override", type=json.loads, default={})
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=400)
    budget.add_argument("--wall-seconds", type=float, help="Fixed training time, warmup and cosine by elapsed fraction")
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--micro", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--eval-rows", type=int, default=64, help="Windows per source")
    parser.add_argument("--split", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--audit", type=Path, help="Recheck manifest and exclude all rows flagged by audit_data.py")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--matched-data", action="store_true",
                        help="Use the same corrected window sampler in old and new code")
    parser.add_argument("--curriculum", action="store_true",
                        help="Use the pretrain phase's length curriculum from --config")
    parser.add_argument("--save-state", action="store_true", help="Include the final Adam and data RNG state")
    args = parser.parse_args()
    if min(args.seq, args.micro, args.tokens, args.steps) <= 0 or args.micro % args.seq or args.tokens % args.micro:
        parser.error("--tokens must be divisible by --micro and --micro by --seq")
    if args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0):
        parser.error("--wall-seconds must be finite and positive")
    if args.split == "confirm" and not args.audit:
        parser.error("--split confirm requires --audit to screen train/validation overlap")
    sys.path.insert(0, str(args.source.resolve()))
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import torch
    from chronos.config_schema import canonical_config_dict, file_sha256
    from chronos.mlx.training.longrun import LongRun, PhaseSpec, RunSpec
    from chronos.model.factory import count_parameters

    if args.matched_data:
        # Load just the sampler from this checkout when comparing against
        # an archived model. Do not modify that source tree or its classes.
        path = ROOT / "chronos/data/shards.py"
        reader = importlib.util.spec_from_file_location("matched_windows", path)
        matched = importlib.util.module_from_spec(reader)
        reader.loader.exec_module(matched)

    class Trial(LongRun):
        def _source(self, phase):
            source = super()._source(phase)
            if args.matched_data:
                source.stream = matched.PackedTokenStream(str(data / "shards/pretrain/train"), phase.seq_len,
                                    dtype=matched.manifest_dtype(data / "shards"), seed=args.seed)
            return source

        def _micro_step(self, grad_fn, ids, labels):
            nonlocal step_hash, step_tokens
            if args.matched_data:
                buf = np.stack((ids, labels), axis=-1).astype("<i4", copy=False).tobytes()
                data_hash.update(buf)
                step_hash.update(buf)
                step_tokens += ids.size
                if step_tokens == args.tokens:
                    width = str(ids.shape[1])
                    context_steps[width] = context_steps.get(width, 0) + 1
                    step_digests.append(step_hash.hexdigest())
                    step_hash, step_tokens = hashlib.sha256(), 0
            else:
                for array in (ids, labels):
                    data_hash.update(np.ascontiguousarray(array).tobytes())
            return super()._micro_step(grad_fn, ids, labels)

        def _periodic_eval(self, source, phase):
            # No access to the confirmation split while tuning.
            self.train_finished = time.monotonic()
            self.train_peak = mx.get_peak_memory()
            self.train_usage = snapshot()

    data_hash = hashlib.sha256()
    step_hash, step_tokens, step_digests = hashlib.sha256(), 0, []
    context_steps = {}
    random.seed(args.seed)
    source_config = json.loads(args.config.read_text())
    config = source_config.get("model_config", source_config) | args.override
    out = args.out.resolve()
    data = args.data.resolve()
    out.mkdir(parents=True, exist_ok=False)
    phase = PhaseSpec("pretrain", 1.0, args.lr, args.tokens, micro_tokens=args.micro, seq_len=args.seq,
                      warmup_fraction=args.warmup, min_lr_ratio=0.1, weight_decay=0.1, grad_clip=1.0)
    if args.curriculum:
        schedule = next(p for p in source_config["phases"] if p["name"] == "pretrain")
        phase.seq_len_curriculum = schedule["seq_len_curriculum"]
        if any(args.micro % int(n) for _, n in phase.seq_len_curriculum):
            parser.error("each context in the matched curriculum must divide --micro")
    spec = RunSpec(str(out), str(data / "shards"), str(data / "tokenizer"), config, [phase],
                   seed=args.seed, dtype="bfloat16", schedule="time" if args.wall_seconds else "step", log_every_steps=20,
                   validate_every_s=1e9, checkpoint_every_s=1e9, tensor_stats_every_s=0.0,
                   extra={"mlx_compile": "on", "mlx_cache_limit_gb": 3.0})
    run = Trial(spec)
    if not args.wall_seconds:
        run.state["phase_total"] = args.steps
    excluded = []
    if args.audit:
        audit = json.loads(args.audit.read_text())
        section = audit["tests"][str(args.seq)]
        if section[args.split] != args.eval_rows:
            parser.error("--eval-rows must match the audited sample")
        verify_audit(data, audit)
        excluded = section["matching_train"] + section["confirm_also_in_dev"]
    samples = list(validation_rows(data, args.seq, args.eval_rows, args.split, excluded))
    if not samples:
        raise RuntimeError("no validation shards")
    params = count_parameters(config)
    weights = hashlib.sha256()
    trunk = hashlib.sha256()
    size = 0
    for key, value in sorted(tree_flatten(run.model.parameters())):
        size += value.size
        weights.update(key.encode())
        raw = np.asarray(value.astype(mx.float32)).tobytes()
        weights.update(raw)
        if key != "recurrent_controller.step_sizes":
            trunk.update(key.encode())
            trunk.update(raw)
    assert size == params["total"], (size, params)
    record = dict(config=canonical_config_dict(run.config, preserve_unknown=False), seed=args.seed,
                  steps=None if args.wall_seconds else args.steps, budget_seconds=args.wall_seconds,
                  tokens_per_step=args.tokens, micro_tokens=args.micro, seq_len=args.seq,
                  peak_lr=args.lr, warmup=args.warmup, split=args.split, eval_rows=args.eval_rows,
                  excluded=excluded, kept_rows_per_source=len(samples[0][1]),
                  device=mx.device_info()["device_name"], mlx=mx.__version__, torch=torch.__version__,
                  params=params, initial_sha256=weights.hexdigest(), code=run.runtime["code"]["sha256"],
                  initial_excluding_dt_sha256=trunk.hexdigest(),
                  tf32_env=os.environ.get("MLX_ENABLE_TF32"),
                  tokenizer_sha256=file_sha256(str(data / "tokenizer/tokenizer.json")),
                  sampler_sha256=file_sha256(str((ROOT if args.matched_data else args.source) / "chronos/data/shards.py")),
                  matched_data=args.matched_data, curriculum=phase.seq_len_curriculum,
                  steps_per_context=context_steps,
                  hash_format="token_target_le32" if args.matched_data else "micro_arrays",
                  audit_sha256=file_sha256(str(args.audit)) if args.audit else None,
                  runner_sha256=file_sha256(__file__),
                  valid_sha256=hashlib.sha256(b"".join(a.tobytes() for _, a in samples)).hexdigest(),
                  history=[])
    print("initial", params, record["initial_sha256"], flush=True)

    def save():
        tmp = out / "results.tmp"
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "results.json")

    save()
    mx.reset_peak_memory()
    initial_usage = snapshot()
    targets = sorted({x for x in [50, 100, 200, 400, 800, 1200, 1600, 2400, args.steps] if x <= args.steps})
    for target in ([None] if args.wall_seconds else targets):
        if target is None:
            start = time.monotonic()
            run.run_phase(0, start + args.wall_seconds)
            target = record["steps"] = run.state["phase_step"]
            record["training_wall_seconds"] = run.train_finished - start
            if not target:
                raise RuntimeError("no optimizer step finished within the training budget")
        else:
            run.run_phase(0, time.monotonic() + 86400, max_steps=target - run.state["phase_step"])
        assert run.state["phase_step"] == target and not run.state.get("rollbacks", 0)
        item = dict(step=target, train_seconds=run.state["elapsed_s"], tokens=run.state["tokens_seen"],
                    raw_dt=run.model.recurrent_controller.step_sizes.tolist(), data_sha256=data_hash.hexdigest())
        item["effective_dt"] = effective_steps(run.config, item["raw_dt"])
        if args.split == "dev" or target == record["steps"]:
            item.update(evaluate(run.model, samples, args.micro // args.seq))
        record["history"].append(item)
        if args.matched_data:
            assert len(step_digests) == target and step_tokens == 0
            (out / "steps.sha256").write_text("\n".join(step_digests) + "\n")
            record["step_log_sha256"] = file_sha256(str(out / "steps.sha256"))
        save()
        print("measurement", item, flush=True)
    record["peak_mlx_bytes"] = mx.get_peak_memory()
    record["peak_through_training_bytes"] = run.train_peak
    record["os_training"] = span(initial_usage, run.train_usage)
    record["compile"] = run._grad_fn.stats
    record["weights_sha256"] = file_sha256(str(out / "chronos_pretrain.pth"))
    if args.save_state:
        record["resume_sha256"] = file_sha256(run.save_state())
    assert record["weights_sha256"] and record["history"][-1]["tokens"] == record["steps"] * args.tokens
    if args.sweep:
        record["depth_sweep"] = {
            str(d): evaluate(run.model, samples, args.micro // args.seq, d)
            for d in sorted({1, max(1, run.config.recurrent_depth // 2)}) if run.config.recurrent_enabled
        }
    save()
    print("done", record["history"][-1], record.get("depth_sweep"), flush=True)


if __name__ == "__main__":
    main()
