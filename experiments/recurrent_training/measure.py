"""Measure strict SSD and full-memory MLX decoding in isolated worker processes.

In the audited run only the sampler is replaced. Both workers consume the
same tokens, including after any disagreement. Decode counters exclude prefill.
The optional timing pass restores the native greedy sampler and discards logits.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

if __package__:
    from .footprint import UncachedPages, snapshot, span
    from .train import ROOT, validation_rows, verify_audit
else:
    from footprint import UncachedPages, snapshot, span
    from train import ROOT, validation_rows, verify_audit


def audit_prompts(data, width, count, split, audit=None):
    """Retain the first requested rows after filtering the complete audited draw."""
    if audit is None:
        return list(validation_rows(data, width, count, split))
    section = audit["tests"][str(width)]
    rejected = section["matching_train"] + section["confirm_also_in_dev"]
    rows = list(validation_rows(data, width, section[split], split, rejected))
    if any(len(batch) < count for _, batch in rows):
        raise ValueError("insufficient audited prompts")
    return [(name, batch[:count]) for name, batch in rows]


def greedy_timing(engine, prompts, args, opts, lazy):
    """Time the ordinary streaming API. There is no per-token logging or model inspection."""
    import mlx.core as mx
    digest = hashlib.sha256()
    first, intervals, durations = [], [], []
    requests = []
    mx.reset_peak_memory()
    start_usage = snapshot()
    for name, batch in prompts:
        for row in batch:
            ids = mx.array(row[None, :args.prefix], dtype=mx.int32)
            mx.eval(ids)
            if lazy:
                engine._prefetch_q.join()
            before = engine.store.stats().get("page_materializations", 0)
            tokens, ticks = [], []
            start = time.perf_counter()
            for token in engine.generate(ids, max_new_tokens=args.greedy_tokens, temperature=0.0,
                                         eos_token_id=None, **opts.generate_kwargs()):
                ticks.append(time.perf_counter())
                tokens.append(token)
            duration = time.perf_counter() - start
            assert len(tokens) == args.greedy_tokens
            digest.update(np.asarray(tokens, dtype="<i4").tobytes())
            durations.append(duration)
            first.append(ticks[0] - start)
            intervals.extend(np.diff(ticks))
            if lazy:
                engine._prefetch_q.join()
                assert not engine._runtime_stat_fields().get("prefetch_errors", 0)
                assert engine.store.stats()["peak_resident_pages"] <= args.pages
            reads = engine.store.stats().get("page_materializations", 0) - before
            requests.append(dict(source=name, elapsed_s=duration, ttft_s=first[-1], decode_s=ticks[-1]-ticks[0],
                                 reads_including_prefill=reads, tokens=len(tokens)))
    return dict(timing="greedy streaming after the teacher trace, no logits copied to host", requests=requests,
                os_usage=span(start_usage, snapshot()),
                tokens=len(requests)*args.greedy_tokens, generated_sha256=digest.hexdigest(),
                tokens_per_second=len(intervals)/sum(intervals),
                end_to_end_tokens_per_second=args.greedy_tokens*len(requests)/sum(durations),
                median_first_token_ms=1000*float(np.median(first)), peak_mlx_bytes=mx.get_peak_memory(),
                median_interval_ms=1000*float(np.median(intervals)),
                p95_interval_ms=1000*float(np.quantile(intervals, .95)))


def process(args, folder, lazy):
    sys.path.insert(0, str(args.source.resolve()))
    import mlx.core as mx
    import psutil
    import torch
    from chronos.config_schema import file_sha256
    from chronos.lazy_experts import LazyOptions, build_mlx_lazy_engine, warm_ids
    from chronos.mlx.inference import ChronosMLXInferenceEngine
    from chronos.mlx.kv_quant import entry_nbytes, cache_arrays
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.telemetry import code_fingerprint
    from chronos.model.checkpoint import chronos_config_from_checkpoint, load_checkpoint_state_dict
    from chronos.model.model_chronos import ChronosForCausalLM
    from chronos.precision import resolve_mlx

    tag = "lazy" if lazy else "full"
    mx.set_cache_limit(128 * 2**20)
    checkpoint = str(args.checkpoint.resolve())
    cfg, _ = chronos_config_from_checkpoint(checkpoint)
    trained_current = bool(getattr(cfg, "lambda_lookahead_current", 0))
    if args.history_only:
        cfg.lambda_lookahead_current = 0.0
    if not 0 < args.pages < cfg.num_experts:
        raise ValueError("use a strictly partial page budget")
    precision = resolve_mlx(args.dtype).compute
    size = cfg.hidden_size * cfg.moe_intermediate_size * cfg.num_hidden_layers * 3
    page_bytes = size * getattr(mx, precision).size
    opts = LazyOptions(paging=args.paging, residency=args.residency, decode_wait_s=args.wait_ms / 1000)
    audit = json.loads(args.audit.read_text()) if args.audit else None
    prompts = audit_prompts(args.data, args.prefix + args.decode, args.rows, args.split, audit)
    if not prompts:
        raise ValueError("no validation shards")
    record = dict(weights=file_sha256(checkpoint), pages=args.pages, dtype=precision,
                  code=code_fingerprint()["sha256"], runner_sha256=file_sha256(__file__),
                  audit_sha256=file_sha256(str(args.audit)) if args.audit else None,
                  page_bytes=page_bytes, num_experts=cfg.num_experts,
                  resident_model_expert_bytes=cfg.num_experts * page_bytes,
                  sources=[p for p, _ in prompts], split=args.split, rows=args.rows,
                  prefix=args.prefix, decode=args.decode, device=mx.device_info()["device_name"],
                  mlx=mx.__version__, options=opts.as_dict(), current_head_trained=trained_current,
                  history_only=args.history_only, uncached_pages=args.uncached_pages,
                  data_sha256=hashlib.sha256(b"".join(r.tobytes() for _, r in prompts)).hexdigest())
    proc = psutil.Process()
    record["rss_initial"] = proc.memory_info().rss
    initial_usage = snapshot()
    start = time.perf_counter()
    if lazy:
        cfg.max_resident_experts = cfg.offload_working_set_experts = args.pages
        cfg.ram_budget_mb = (args.pages * page_bytes) / 2**20
        engine, info = build_mlx_lazy_engine(checkpoint, cfg, opts, cache_root=str(folder / "cache"), dtype=precision)
        record["layout"] = info["paging_resolved"]
    else:
        with torch.device("meta"):
            pt = ChronosForCausalLM(cfg)
        pt.load_state_dict(load_checkpoint_state_dict(checkpoint, mmap=True), assign=True)
        model = ChronosMLXModel.from_chronos_pytorch(pt.eval(), cfg, dtype=precision)
        del pt
        engine = ChronosMLXInferenceEngine(model, cfg, ssd_dir=str(folder / "full"))
        engine.store.storage_format = "full_dram"
    reader, original = None, None
    try:
        if lazy and args.uncached_pages:
            from chronos.mlx import expert_store
            reader = UncachedPages(engine.store, folder / "uncached")
            original = expert_store.load_pages
            expert_store.load_pages = reader
        if lazy:
            engine.store.warm_up(warm_ids(cfg, info))
            assert engine.store._warm_capacity == args.pages and engine.store.page_bytes == page_bytes
        gc.collect()
        mx.synchronize()
        record["startup_s"] = time.perf_counter() - start
        record["setup_active_mlx"] = mx.get_active_memory()
        record["setup_peak_mlx"] = mx.get_peak_memory()
        record["rss_setup"] = proc.memory_info().rss
        record["os_setup"] = span(initial_usage, snapshot())
        mx.reset_peak_memory()
        fields = ("cache_hits", "cache_misses", "prediction_hits", "prediction_total", "sync_ssd_loads",
                  "decode_first_hits", "decode_first_total", "decode_first_predicted",
                  "cold_prediction_hits", "cold_prediction_total", "cluster_loads", "cluster_experts_loaded",
                  "page_materializations", "materialized_page_bytes", "coalesced_waits",
                  "prefetch_queue_drops", "prefetch_wait_time_s", "on_demand_load_time_s")
        rows = sum(len(data) for _, data in prompts)
        shape = (rows, args.decode + 1, cfg.vocab_size)
        output = np.memmap(folder / f"{tag}.bin", mode="w+", dtype=np.float32, shape=shape)
        original_sample = engine._sample
        result = collections.Counter()
        details = []
        for source, samples in prompts:
            for row in samples:
                index = len(details)
                count, unique, selections = 0, 0, 0
                before, before_os = {}, {}

                def teacher(logits, temperature, top_p):
                    nonlocal count, unique, selections, before, before_os
                    output[index, count] = np.asarray(logits[0].astype(mx.float32))
                    if count == 0:
                        before = {**engine._runtime_stat_fields(), **engine.store.stats()}
                        if reader:
                            before.update(reader.stats())
                        before_os = snapshot()
                    else:
                        chosen = [idx.reshape(-1) for layer in engine.model.layers
                                  for idx in layer.mlp.iteration_topk_indices]
                        used = mx.concatenate(chosen).tolist()
                        unique += len(set(used))
                        selections += len(used)
                    token = int(row[args.prefix + count])
                    count += 1
                    return mx.array([token], dtype=mx.int32)

                engine._sample = teacher
                prompt = mx.array(row[None, :args.prefix])
                tokens = list(engine.generate(prompt, max_new_tokens=args.decode + 1, temperature=0.0,
                                              eos_token_id=None, **opts.generate_kwargs()))
                assert tokens == row[args.prefix:].tolist()
                if lazy:
                    # Include queued reads finishing just after the last token.
                    engine._prefetch_q.join()
                after = {**engine.last_stats, **engine._runtime_stat_fields(), **engine.store.stats()}
                delta = {k: after.get(k, 0) - before.get(k, 0) for k in fields}
                usage = span(before_os, snapshot())
                if usage:
                    delta["os_disk_read_bytes"] = usage["diskio_bytesread"]
                    delta["os_pageins"] = usage["pageins"]
                if reader:
                    delta.update({k: v - before[k] for k, v in reader.stats().items()})
                    if delta["uncached_calls"] != delta["page_materializations"]:
                        raise ValueError("physical request and logical page counts differ")
                delta.update(decode_s=after["decode_time_s"], prefill_s=after["prefill_time_s"],
                             unique=unique, selections=selections)
                if lazy:
                    assert delta["cache_hits"] + delta["cache_misses"] == selections
                    assert delta["decode_first_total"] == unique
                    assert after["peak_resident_pages"] <= args.pages
                    assert after.get("prefetch_errors", 0) == 0
                    assert 0 < after["peak_dispatch_pages"] <= args.pages
                    record["peak_dispatch_pages"] = max(record.get("peak_dispatch_pages", 0),
                                                        after["peak_dispatch_pages"])
                result.update(delta)
                details.append(dict(source=source, **delta))
        output.flush()
        output = None  # release the audit mapping before timing the real sampler
        engine._sample = original_sample
        record.update(shape=shape, details=details, decode_totals=dict(result), rss_end=proc.memory_info().rss,
                      peak_mlx_bytes=mx.get_peak_memory(), decode_tokens=args.decode * rows,
                      unique_per_token=result["unique"] / (args.decode * rows),
                      measured_tok_s=args.decode * rows / max(1e-9, result["decode_s"]))
        if lazy:
            record["page_peak"] = engine.store.stats()["peak_resident_pages"]
            record["expert_bytes_peak"] = record["page_peak"] * page_bytes
            record["hit_rate"] = result["cache_hits"] / result["selections"]
            record["first_use_hit_rate"] = result["decode_first_hits"] / result["decode_first_total"]
            record["first_use_predicted"] = result["decode_first_predicted"] / result["decode_first_total"]
            assert result["materialized_page_bytes"] == result["page_materializations"] * page_bytes
            record["logical_page_reads_per_token"] = result["page_materializations"] / (args.decode * rows)
        else:
            ids = mx.array(prompts[0][1][:1, :-1])
            _, _, kv = engine.model(ids, logits_to_keep=1)
            mx.eval(cache_arrays(kv))
            record["kv_slots"] = len(kv)
            record["kv_bytes"] = sum(map(entry_nbytes, kv))
            record["kv_by_layer"] = list(map(entry_nbytes, kv))
            np.save(folder / "labels.npy", np.concatenate([rows[:, args.prefix:] for _, rows in prompts]))
            del kv, ids
        if args.greedy_tokens:
            gc.collect()
            mx.synchronize()
            record["greedy"] = greedy_timing(engine, prompts, args, opts, lazy)
        (folder / f"{tag}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    finally:
        engine.stop()
        if original is not None:
            expert_store.load_pages = original
            reader.close()


def compare(folder):
    data = {key: json.loads((folder / f"{key}.json").read_text()) for key in ("full", "lazy")}
    for k in ("weights", "shape", "data_sha256", "dtype", "code", "runner_sha256", "audit_sha256"):
        assert data["full"][k] == data["lazy"][k], k
    labels = np.load(folder / "labels.npy")
    shape = tuple(data["full"]["shape"])
    full, lazy = [np.memmap(folder / f"{tag}.bin", mode="r", dtype=np.float32, shape=shape)
                  for tag in ("full", "lazy")]
    # Bound the auditor as well as the engines. Converting all full-vocabulary
    # logits to doubles at once would dominate DRAM on long traces.
    def nll(logits, target):
        x = logits.astype(np.float64)
        x -= x.max(axis=-1, keepdims=True)
        selected = x[np.arange(len(x)), target]
        return float((np.log(np.exp(x, out=x).sum(axis=1)) - selected).sum())

    full, lazy = full.reshape(-1, shape[-1]), lazy.reshape(-1, shape[-1])
    labels = labels.reshape(-1)
    assert len(full) == len(labels)
    max_abs = full_nll = lazy_nll = 0.
    matches = 0
    for start in range(0, len(full), 64):
        chunk = slice(start, start + 64)
        a, b, y = full[chunk], lazy[chunk], labels[chunk]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        max_abs = max(max_abs, float(np.abs(a - b).max()))
        matches += int((a.argmax(-1) == b.argmax(-1)).sum())
        full_nll += nll(a, y)
        lazy_nll += nll(b, y)
    data["comparison"] = dict(max_abs=max_abs, full_ce=full_nll / labels.size, lazy_ce=lazy_nll / labels.size,
                              greedy_matches=matches, total_predictions=int(labels.size))
    if "greedy" in data["full"]:
        data["comparison"]["greedy_stream_identical"] = (
            data["full"]["greedy"]["generated_sha256"] == data["lazy"]["greedy"]["generated_sha256"])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT, help="Use the same frozen inference code for both workers")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=64)
    p.add_argument("--decode", type=int, default=32)
    p.add_argument("--greedy-tokens", type=int, default=0,
                   help="After auditing, time this many free-running tokens per prompt with the original sampler")
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--audit", type=Path, help="Overlap audit for prefix+decode tokens, plus the last target")
    p.add_argument("--split", choices=("dev", "confirm"), default="dev")
    p.add_argument("--pages", type=int, default=6)
    p.add_argument("--paging", choices=("auto", "cluster", "expert"), default="auto")
    p.add_argument("--uncached-pages", action="store_true",
                   help="macOS only, use private per-expert files and F_NOCACHE to stress disk reads")
    p.add_argument("--residency", choices=("planned", "window", "forecast"), default="planned")
    p.add_argument("--wait-ms", type=float, default=12.0)
    p.add_argument("--history-only", action="store_true",
                   help="Ablate the sampled-token forecast, preserving future heads and model weights")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--worker", choices=("full", "lazy"), help=argparse.SUPPRESS)
    p.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.uncached_pages and (args.paging != "expert" or sys.platform != "darwin"):
        p.error("--uncached-pages needs --paging expert on macOS")
    if min(args.prefix, args.decode, args.rows) < 1 or args.greedy_tokens < 0 or args.greedy_tokens == 1:
        p.error("prefix, decode and rows must be positive, greedy tokens must be zero or at least two")
    if args.worker:
        return process(args, args.scratch, args.worker == "lazy")
    if args.out.exists():
        p.error(f"refusing to overwrite {args.out}")
    if args.audit:
        sys.path.insert(0, str(args.source.resolve()))
        verify_audit(args.data, json.loads(args.audit.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        for mode in ("full", "lazy"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", mode,
                            "--scratch", directory], check=True)
        record = compare(Path(directory))
    with args.out.open("x") as fh:
        json.dump(record, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print("comparison", record["comparison"], "hit rate", record["lazy"]["hit_rate"],
          "KV bytes", record["full"]["kv_bytes"])


if __name__ == "__main__":
    main()
