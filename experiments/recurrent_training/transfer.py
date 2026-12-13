"""Paired assistant fine-tuning and independent transfer tests on the 30M package.

Training continues from the same run's model, Adam state and update counter.
Evaluate the exported weights in a fresh process with --evaluate. This script
only reads local checkpoints produced by the training harness.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from .audit_transfer import sft_records, translation_records, verify
    from .score import predictions
    from .train import ROOT
else:
    from audit_transfer import sft_records, translation_records, verify
    from score import predictions
    from train import ROOT


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def train(args, audit):
    from chronos.config_schema import file_sha256
    from chronos.mlx.training.longrun import LongRun, PhaseSpec, RunSpec
    from chronos.mlx.training.telemetry import code_fingerprint
    import mlx.core as mx
    root = args.run.resolve()
    pre = json.loads((root / "results.json").read_text())
    if code_fingerprint()["sha256"] != pre["code"]:
        raise ValueError("the continuation must use the pretraining implementation")
    spec = json.loads((root / "run_spec.json").read_text())
    resume = root / "checkpoints/latest.state.pkl"
    if not resume.is_file() or file_sha256(str(resume)) != pre.get("resume_sha256"):
        raise ValueError("need the verified final state from train.py --save-state")
    if pre["tokenizer_sha256"] != audit["checked"]["tokenizer/tokenizer.json"]:
        raise ValueError("tokenizer changed since pretraining")
    recipe = json.loads(args.config.read_text())
    opts = next(p for p in recipe["phases"] if p["name"] == "sft").copy()
    for key, value in (("micro_tokens", args.micro), ("seq_len", args.seq), ("tokens_per_step", args.tokens)):
        if value is not None:
            opts[key] = value
    phase = PhaseSpec(**opts)
    if (not phase.pack_sft or min(phase.micro_tokens, phase.tokens_per_step, phase.seq_len, args.steps) < 1
            or phase.tokens_per_step % phase.micro_tokens or phase.micro_tokens % phase.seq_len):
        raise ValueError("the paired SFT test needs full microbatches of packed rows")
    sampler = ROOT / "chronos/data/shards.py"
    loader = importlib.util.spec_from_file_location("paired_sft", sampler)
    matched = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(matched)
    digests = []
    step_digest = hashlib.sha256()
    count = labels_seen = 0

    class Trial(LongRun):
        def _source(self, phase):
            source = super()._source(phase)
            source.records = matched.SFTRecords(str(args.data / "shards/sft/train"),
                                               dtype=np.dtype(audit["dtype"]), seed=pre["seed"])
            return source

        def _micro_step(self, grad_fn, ids, labels):
            nonlocal step_digest, count, labels_seen
            step_digest.update(np.stack((ids, labels), -1).astype("<i4", copy=False).tobytes())
            labels_seen += int(np.count_nonzero(labels != -100))
            count += ids.size
            if count == phase.tokens_per_step:
                digests.append(step_digest.hexdigest())
                step_digest, count = hashlib.sha256(), 0
            return super()._micro_step(grad_fn, ids, labels)

        def _periodic_eval(self, source, phase):
            pass

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec.update(run_dir=str(out), tokenizer_dir=str(args.data / "tokenizer"),
                shards_dir=str(args.data / "shards"), schedule="step", init_checkpoint=None,
                phases=[PhaseSpec(**spec["phases"][0]), phase])
    run = Trial(RunSpec(**spec))
    # Never modify the pretraining directory. Only the reader needs its location.
    new_dir = run.ckpt_dir
    run.ckpt_dir = str(resume.parent)
    try:
        if not run.try_resume() or run.state["phase_step"] != pre["steps"]:
            raise ValueError("missing final pretraining state")
    finally:
        run.ckpt_dir = new_dir
    if "sft" in run.state["rng"] or run.optimizer.step.item() != pre["steps"]:
        raise ValueError("unexpected SFT input state or Adam step at the phase boundary")
    run.state.update(phase_index=1, phase_step=0, phase_total=args.steps, lr_scale=1.0,
                     phase_budget_s=None, phase_wall_s=0.0)
    already = run.state["elapsed_s"]
    mx.reset_peak_memory()
    run.run_phase(1, time.monotonic() + 86400)
    assert len(digests) == args.steps == run.state["phase_step"] and count == 0
    assert not run.state.get("rollbacks", 0)
    assert labels_seen + pre["history"][-1]["tokens"] == run.state["tokens_seen"]
    assert run.optimizer.step.item() == pre["steps"] + args.steps
    (out / "steps.sha256").write_text("\n".join(digests) + "\n")
    result = dict(seed=pre["seed"], params=pre["params"], pretrain_weights=pre["weights_sha256"],
                  pretrain_state=pre["resume_sha256"], audit_sha256=file_sha256(str(args.audit)),
                  sampler_sha256=file_sha256(str(sampler)), runner_sha256=file_sha256(__file__),
                  code=run.runtime["code"]["sha256"], phase=opts, steps=args.steps,
                  step_log_sha256=file_sha256(str(out / "steps.sha256")),
                  tokens=phase.tokens_per_step * args.steps, targets=labels_seen,
                  train_seconds=run.state["elapsed_s"] - already, peak_mlx_bytes=mx.get_peak_memory(),
                  compile=run._grad_fn.stats, adam_step=run.optimizer.step.item(),
                  weights_sha256=file_sha256(str(out / "chronos_sft.pth")))
    result["resume_sha256"] = file_sha256(run.save_state())
    write_json(out / "results.json", result)
    print("SFT", result["steps"], "targets", labels_seen, "stream", result["step_log_sha256"], flush=True)


def supervised_batches(records, max_width, budget):
    """Right-pad equal-width buckets, score every labelled token after the causal shift."""
    buckets = defaultdict(list)
    for row, (tokens, target, _) in enumerate(records):
        if not target.any() or target[0] or len(target) != len(tokens):
            raise ValueError(f"invalid assistant mask in validation row {row}")
        width = len(tokens) - 1
        if width > max_width:
            raise ValueError(f"validation row {row} exceeds the context window")
        bucket = min(max_width, max(64, 1 << (width - 1).bit_length()))
        buckets[bucket].append(row)
    for width, rows in sorted(buckets.items()):
        batch = min(64, max(1, budget // width))
        for start in range(0, len(rows), batch):
            part = rows[start:start+batch]
            x = np.zeros((len(part), width), dtype=np.int32)
            y = np.full(x.shape, -100, dtype=np.int32)
            for i, idx in enumerate(part):
                ids, keep, _ = records[idx]
                n = len(ids) - 1
                x[i, :n] = ids[:-1]
                y[i, :n] = np.where(keep[1:], ids[1:].astype(np.int32), -100)
            yield np.asarray(part), x, y


def answer_scores(model, records, budget):
    import mlx.core as mx
    from chronos.expert_clusters import segment_ids_mx
    cfg = model.config
    totals = np.zeros((len(records), 4), np.float64)
    digest = hashlib.sha256()
    for rows, x, y in supervised_batches(records, cfg.max_position_embeddings, budget):
        digest.update(np.stack((x, y), -1).astype("<i4", copy=False).tobytes())
        ids = mx.array(x)
        segments = segment_ids_mx(ids) if cfg.document_masking else None
        hidden, _, _ = model(ids, return_hidden=True, segments=segments)
        live = np.flatnonzero(y.reshape(-1) != -100).astype(np.int32)
        h = hidden.reshape(-1, hidden.shape[-1])[mx.array(live)]
        targets = mx.array(y.reshape(-1)[live])
        values = predictions(h, model.head_weight(), targets, cfg.ce_chunk_size or 1024)
        counts = (y != -100).sum(axis=1)
        totals[rows, 0] = counts
        totals[rows, 1:] = np.add.reduceat(values, np.r_[0, counts.cumsum()[:-1]], axis=0, dtype=np.float64)
    assert (totals[:, 0] > 0).all() and np.isfinite(totals).all()
    assert sum(int(mask.sum()) for _, mask, _ in records) == totals[:, 0].sum()
    n, loss, top1, top5 = totals.sum(axis=0)
    return dict(tokens=int(n), ce=loss/n, ppl=math.exp(loss/n), top1=top1/n, top5=top5/n,
                data_sha256=digest.hexdigest(), records=len(records), columns=["tokens", "nll", "hits1", "hits5"],
                totals=totals.tolist())


def corpus_metric(metric, outputs, references):
    """Preserve numeric sufficient statistics for paired corpus resampling."""
    value = metric.corpus_score(outputs, [references]).score
    stats = metric._extract_corpus_statistics(outputs, [references])
    total = np.asarray(stats, dtype=np.int64).sum(axis=0)
    replay = metric._compute_score_from_stats(total.tolist()).score
    if not math.isclose(replay, value, abs_tol=1e-10):
        raise ValueError("corpus statistics do not match the reported score")
    return value, dict(signature=str(metric.get_signature()), records=stats)


def generate(model, data, records):
    """Greedy English to Chinese generation, no reference tokens in the model input."""
    import mlx.core as mx
    from tokenizers import Tokenizer
    import sacrebleu
    tok = Tokenizer.from_file(str(data / "tokenizer/tokenizer.json"))
    end = tok.token_to_id("<|im_end|>")
    if end is None:
        raise ValueError("tokenizer lacks a chat stop token")
    by_length = defaultdict(list)
    results = [None] * len(records)
    truncated = 0
    head = model.head_weight().astype(mx.float32)
    for i, (tokens, mask, (_, en, _)) in enumerate(records):
        prefix = tokens[:np.flatnonzero(mask)[0]].tolist()
        limit = min(160, int(1.6 * len(tok.encode(en, add_special_tokens=False).ids)) + 16)
        by_length[len(prefix)].append((i, prefix, limit))
    for _, group in sorted(by_length.items()):
        for off in range(0, len(group), 32):
            batch = group[off:off+32]
            x = mx.array([p for _, p, _ in batch], dtype=mx.int32)
            stopped = set()
            cache = None
            outputs = [[] for _ in batch]
            while len(stopped) < len(batch):
                # The archived implementation has no logits_to_keep argument.
                # Apply exactly the same FP32 output projection in both arms.
                hidden, _, cache = model(x, cache=cache, return_hidden=True)
                logits = hidden[:, -1].astype(mx.float32) @ head.T
                x = mx.argmax(logits, axis=-1, keepdims=True).astype(mx.int32)
                for j, ((_, _, limit), token) in enumerate(zip(batch, x[:, 0].tolist())):
                    if j in stopped:
                        continue
                    if token != end:
                        outputs[j].append(token)
                    if token == end or len(outputs[j]) >= limit:
                        truncated += int(token != end)
                        stopped.add(j)
            for (i, _, _), out in zip(batch, outputs):
                results[i] = tok.decode(out, skip_special_tokens=True)
    refs = [r[2][2] for r in records]
    bleu, bleu_stats = corpus_metric(sacrebleu.metrics.BLEU(tokenize="zh"), results, refs)
    chrf, chrf_stats = corpus_metric(sacrebleu.metrics.CHRF(), results, refs)
    return dict(samples=len(results), bleu_zh=bleu, chrf=chrf, sacrebleu=sacrebleu.__version__,
                statistics=dict(bleu_zh=bleu_stats, chrf=chrf_stats), limit_reached=truncated,
                empty=sum(not s.strip() for s in results),
                outputs_sha256=hashlib.sha256(json.dumps(results, ensure_ascii=False).encode()).hexdigest())


def evaluate(args, audit):
    from chronos.config_schema import file_sha256
    from chronos.model.checkpoint import chronos_config_from_checkpoint
    from chronos.mlx.training.trainer import _load_mlx_from_checkpoint
    from chronos.mlx.training.telemetry import code_fingerprint
    import mlx.core as mx
    result = json.loads((args.run / "results.json").read_text())
    if code_fingerprint()["sha256"] != result["code"]:
        raise ValueError("the evaluator must use the same implementation as training")
    checkpoint = args.run / ("chronos_sft.pth" if "pretrain_state" in result else "chronos_pretrain.pth")
    if file_sha256(str(checkpoint)) != result["weights_sha256"]:
        raise ValueError("model checksum differs from its run")
    mx.set_cache_limit(1024**3)
    config, _ = chronos_config_from_checkpoint(str(checkpoint))
    model = _load_mlx_from_checkpoint(config, str(checkpoint), "bfloat16")
    model.eval()
    report = dict(weights=result["weights_sha256"], seed=result["seed"],
                  audit_sha256=file_sha256(str(args.audit)), runner_sha256=file_sha256(__file__))
    dtype = np.dtype(audit["dtype"])
    for name, iterator in (("sft", sft_records(args.data / "shards/sft/valid", dtype)),
                           ("flores", translation_records(args.data, dtype))):
        section = audit["tests"][name]
        exclude = set(section["exclude"])
        records = [r for i, r in enumerate(iterator) if i not in exclude]
        assert len(records) == section["records"] - len(exclude)
        if args.limit:
            records = records[:args.limit]
        report[name] = answer_scores(model, records, args.batch_tokens)
        print(name, {k:v for k,v in report[name].items() if k != "totals"}, flush=True)
        if name == "flores" and args.generate:
            report["generation"] = generate(model, args.data, records)
            print({k:v for k,v in report["generation"].items() if k != "statistics"}, flush=True)
    write_json(args.out, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Matched pretraining run, or the run to evaluate")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Original recipe containing the SFT phase")
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--seq", type=int)
    p.add_argument("--micro", type=int)
    p.add_argument("--tokens", type=int)
    p.add_argument("--out", type=Path, required=True, help="New run directory or evaluation JSON")
    p.add_argument("--evaluate", action="store_true", help="Evaluate a saved checkpoint without updating it")
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--generate", action="store_true", help="Also measure BLEU and chrF on English to Chinese output")
    p.add_argument("--limit", type=int, default=0, help="Limit test records for a smoke test")
    args = p.parse_args()
    if not args.evaluate and not args.config:
        p.error("training requires --config")
    if args.limit < 0 or args.batch_tokens < 1:
        p.error("invalid evaluation budget")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.source.resolve()))
    args.data = args.data.resolve()
    audit = json.loads(args.audit.read_text())
    if verify(args.data, audit["checked"]) != audit["checked"]:
        raise ValueError("transfer data inventory changed")
    if args.evaluate:
        evaluate(args, audit)
    else:
        train(args, audit)


if __name__ == "__main__":
    main()
