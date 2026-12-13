"""Exercise real page files and compare every parameter before and after resume.

MLX pages the expert optimizer. Torch can additionally restrict the expert
weights used in each forward. Report persistent arrays and logical file bytes
separately. Neither quantity measures operating-system cache or NAND traffic.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def mlx_trial(data, folder, base):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from chronos.mlx.training.longrun import LongRun, PhaseSpec, RunSpec
    from chronos.model.checkpoint import resolve_checkpoint_tokenizer

    config = base | dict(max_position_embeddings=128, embedding_scale=16., embedding_lr_scale=3.,
                         recurrent_depth_jitter=1., recurrent_strategy="scheduled",
                         depth_schedule_warmup_fraction=0., page_size_mb=4, router_scope="shared",
                         lookahead_input_detach=True, lambda_lookahead_current=.2,
                         lambda_page_budget=.015, page_budget_experts=5, ce_chunk_size=32,
                         activation_checkpointing=True, recompute_scope="block")
    phase = PhaseSpec("pretrain", 1., .003, 256, micro_tokens=128, seq_len=64, warmup_fraction=.1)

    def create(name, paged):
        spec = RunSpec(str(folder / name), str(data / "shards"), str(data / "tokenizer"),
                       config | {"optimizer_paging": paged}, [phase], seed=42, dtype="bfloat16",
                       schedule="step", log_every_steps=1, validate_every_s=1e9, checkpoint_every_s=1e9,
                       tensor_stats_every_s=0., extra={"mlx_compile": "on", "mlx_cache_limit_gb": .25})
        run = LongRun(spec)
        run.state["phase_total"] = 5
        return run

    def identical(reference, current):
        left, right = dict(tree_flatten(reference)), dict(tree_flatten(current))
        assert left.keys() == right.keys()
        checks = []
        for key, a in left.items():
            b = right[key]
            assert a.dtype == b.dtype and a.shape == b.shape, key
            checks.append(mx.array_equal(a, b))
        mx.eval(checks)
        assert all(t.item() for t in checks), [k for k, t in zip(left, checks) if not t.item()]
        return len(left)

    def resident(run):
        return sum(v.nbytes for _, v in tree_flatten(run.optimizer.state) if isinstance(v, mx.array))

    end = time.monotonic() + 600
    dense = create("dense", False)
    dense.run_phase(0, end, max_steps=3)
    before = dense.model.parameters()
    dense.run_phase(0, end, max_steps=2)
    final = dense.model.parameters()
    result = {"optimizer_dense_bytes": resident(dense), "tokens": dense.state["tokens_seen"]}
    del dense
    gc.collect()
    paged = create("paged", True)
    paged.run_phase(0, end, max_steps=3)
    result["identical_tensors_at_step_3"] = identical(before, paged.model.parameters())
    result["optimizer_paged_bytes"] = resident(paged)
    result["first_3_updates"] = dict(paged.optimizer.stats)
    assert result["optimizer_paged_bytes"] < result["optimizer_dense_bytes"]
    assert 0 < paged.optimizer.stats["max_page_payload"] <= 4 << 20
    paged.save_state()
    del paged
    gc.collect()
    resumed = create("paged", True)
    assert resumed.try_resume() and resumed.state["phase_step"] == 3
    resumed.run_phase(0, end, max_steps=2)
    result["identical_tensors_at_step_5"] = identical(final, resumed.model.parameters())
    result["last_2_updates"] = resumed.optimizer.stats
    assert resumed.state["tokens_seen"] == result["tokens"] == 1280
    def depths(run):
        rows = map(json.loads, (folder / run / "metrics.jsonl").read_text().splitlines())
        return [row["rec_depth_mean"] for row in rows if "rec_depth_mean" in row]
    result["depths"] = depths("paged")
    assert result["depths"] == depths("dense") and len(set(result["depths"])) > 1
    path = str(folder / "paged" / "chronos_pretrain.pth")
    assert Path(resolve_checkpoint_tokenizer(path, fallback=False)).resolve() == data / "tokenizer"
    return result


def torch_trial(device, folder):
    import torch
    from chronos.model.config import ChronosConfig
    from chronos.model.kernel import load_resume_state, restore_training_state, save_resume_state
    from chronos.trainer.chronos_trainer import ChronosTrainer

    # Each FP32 expert is 384 KiB, so a 1 MiB host cache cannot hold all
    # nine cold experts. The round trip necessarily reads the backing store.
    config = ChronosConfig(hidden_size=128, num_hidden_layers=3, num_attention_heads=4, vocab_size=79,
                           num_experts=4, num_experts_per_tok=2, moe_intermediate_size=256, recurrent_depth=3,
                           prelude_layers=1, coda_layers=1, kv_latent_dim=48, rope_dim=16, rope_layout="per_head",
                           sliding_window_size=8, dropout=0., max_position_embeddings=128, num_key_value_heads=2,
                           lambda_cluster_locality=.3, fallback_mask_prob=0., recurrent_order="layer",
                           lambda_page_budget=.015, page_budget_experts=2, lambda_lookahead_current=.2,
                           recurrent_later_topk=1, router_scope="shared", training_paging=True,
                           offload_working_set_experts=1, activation_checkpointing=True, page_size_mb=1,
                           optimizer_page_dir=str(folder / "torch"), embedding_lr_scale=3., embedding_scale=16.)
    args = SimpleNamespace(device=device, seed=73, dtype="bfloat16", learning_rate=.002,
                           grad_clip=1., cpu_threads=2, accumulation_steps=2)
    trainer = ChronosTrainer(config, args)
    masters = trainer.optimizer.chronos_masters.master_of
    params = [p for k, p in trainer.model.named_parameters() if ".experts." in k]
    losses = []
    snapshot = str(folder / "torch-resume.pth")
    for i in range(1, 8):
        x = torch.randint(2, 79, (2, 16))
        y = x.clone()
        y[0, 5:] = -100
        losses.append(trainer.train_step(x, y, i, 7)[1])
        if i == 6:
            save_resume_state(snapshot, model=trainer.model, optimizer=trainer.optimizer, step=i, scaler=trainer.scaler)
        print(f"torch {device} micro {i}/7 CE {losses[-1]:.6f}", flush=True)
    result = dict(device=device, ce=losses, routing=trainer.paged_training.stats(),
                  resident_expert_elements=sum(p.numel() for p in params),
                  resident_master_elements=sum(masters[id(p)].numel() for p in params),
                  peak_expert_optimizer_bytes=trainer.optimizer.peak_live_expert_state_bytes)
    assert result["routing"]["paged_steps"] == 4
    result["routing"]["weight_store"].pop("root_dir")
    trainer.paged_training.materialize_all()
    result["loads_including_restore"] = trainer.paged_training.stats()["weight_store"]["loads"]
    assert result["loads_including_restore"] > 0
    assert all(torch.equal(p, masters[id(p)].to(p.dtype)) for p in params)
    result["restored_tensors"] = len(params)
    result["total_expert_elements"] = sum(p.numel() for p in params)
    assert result["resident_expert_elements"] == result["resident_master_elements"]
    assert result["total_expert_elements"] == 4 * result["resident_master_elements"]
    restored = ChronosTrainer(config, args)
    restore_training_state(load_resume_state(snapshot), model=restored.model,
                           optimizer=restored.optimizer, scaler=restored.scaler)
    assert torch.equal(torch.randint(2, 79, (2, 16)), x)
    assert restored.train_step(x, y, 7, 7)[1] == losses[-1]
    restored.paged_training.materialize_all()
    a = trainer.optimizer.chronos_masters.pairs
    b = restored.optimizer.chronos_masters.pairs
    assert len(a) == len(b) > 0
    result["resume_compute_identical"] = sum(torch.equal(x, y) for (x, _), (y, _) in zip(a, b))
    result["resume_master_identical"] = sum(torch.equal(x, y) for (_, x), (_, y) in zip(a, b))
    result["master_tensors"] = len(a)
    result["max_abs_master_difference"] = max((x - y).abs().max().item() for (_, x), (_, y) in zip(a, b))
    assert result["resume_compute_identical"] == len(a)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--torch-device", default="mps")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        parser.error(f"refusing to overwrite {args.out}")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        base = json.loads(Path(__file__).with_name("baseline.json").read_text())
        result = {"mlx": mlx_trial(args.data.resolve(), Path(tmp), base),
                  "torch": torch_trial(args.torch_device, Path(tmp))}
    report = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x") as output:
        output.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
