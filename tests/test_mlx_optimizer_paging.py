"""Exact expert Adam paging, snapshots, rollback and repeated-index reductions."""
from __future__ import annotations

import io
import time

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten, tree_map

from chronos.mlx.model import ChronosMLXModel, _lookup_tokens
from chronos.mlx.training.longrun import LongRun, PhaseSpec, RunSpec, _optimizer_restore, _optimizer_snapshot
from chronos.mlx.training.optim import MixedPrecisionAdamW
from chronos.mlx.training.paged_optim import PagedMixedPrecisionAdamW
from chronos.model.config import ChronosConfig


def config(**extra):
    return dict(architecture_version=3, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=96, num_experts=4, num_experts_per_tok=2, num_shared_experts=1,
                moe_intermediate_size=48, recurrent_depth=4, prelude_layers=1, coda_layers=1, min_recurrent_depth=2,
                rope_layout="per_head", kv_latent_dim=12, rope_dim=4, max_position_embeddings=64,
                fallback_mask_prob=0.1, recurrent_depth_jitter=1.0, depth_schedule_warmup_fraction=0.0,
                cluster_locality_mode="segment", lambda_cluster_locality=0.1, embedding_scale=4.0,
                router_scope="shared", **extra)


def identical(a, b):
    first, second = dict(tree_flatten(a)), dict(tree_flatten(b))
    assert first.keys() == second.keys()
    for k, v in first.items():
        assert mx.array_equal(v, second[k]).item(), k


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_adam_pages_are_exact_and_corruption_is_detected(tmp_path, dtype):
    with mx.stream(mx.cpu):
        mx.random.seed(37)
        model = ChronosMLXModel(ChronosConfig(**(config() | {"moe_intermediate_size": 128})))
        model.set_dtype(dtype)
        regular = model.parameters()
        paged = model.parameters()
        def fresh():
            return PagedMixedPrecisionAdamW(.003, page_dir=tmp_path, page_size_mb=1, embedding_lr_scale=3.)
        a, b = MixedPrecisionAdamW(.003, embedding_lr_scale=3.), fresh()
        a.init(regular)
        b.init(paged)
        assert b.stats["page_count"] > 1
        assert not any(".experts." in k and isinstance(x, mx.array) for k, x in tree_flatten(b.state))
        for i in range(4):
            grads = tree_map(lambda p: mx.random.normal(p.shape) * 0.003, regular)
            regular = a.apply_gradients(grads, regular)
            paged = b.apply_gradients(grads, paged)
            mx.eval(regular, paged, a.state, b.state)
            identical(regular, paged)
            if i == 1:
                snap, fh = _optimizer_snapshot(b), io.BytesIO()
                b.write_pages(fh)
                model.update(paged)
                with pytest.raises(ValueError, match="checksum"):
                    _optimizer_restore(fresh(), model, snap, io.BytesIO(fh.getvalue()[:-1]))
                b = fresh()
                fh.seek(0)
                _optimizer_restore(b, model, snap, fh)
        assert b.stats["read_bytes"] and b.stats["written_bytes"]
        assert b.paged_finite and b.step.item() == a.step.item() == 4


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_expert_larger_than_page_preserves_updates_and_limit(tmp_path, dtype):
    with mx.stream(mx.cpu):
        mx.random.seed(561)
        mat = mx.random.normal((513, 517)).astype(dtype)
        regular = paged = {"layer": {"mlp": {"experts": [{"w": mat, "bias": mat[0]}]}}}
        dense = MixedPrecisionAdamW(.004)
        ssd = PagedMixedPrecisionAdamW(.004, page_dir=tmp_path, page_size_mb=1)
        dense.init(regular)
        ssd.init(paged)
        assert ssd.stats["max_page_payload"] <= 2 ** 20
        for _ in range(3):
            grads = tree_map(lambda p: mx.random.normal(p.shape) * .01, regular)
            regular = dense.apply_gradients(grads, regular)
            paged = ssd.apply_gradients(grads, paged)
            mx.eval(regular, paged)
            identical(regular, paged)
            files = ssd._page_paths(int(ssd.state["page_generation"].item()))
            payloads = [sum(x.nbytes for x in mx.load(str(p)).values()) for p in files]
            assert max(payloads) <= 2 ** 20
            assert sum(payloads) == (mat.size + mat.shape[1]) * (8 if dtype == mx.float32 else 12)


def test_paged_longrun_and_jitter_resume(tmp_path):
    with mx.stream(mx.cpu):
        data = tmp_path / "shards"
        for folder in ("train", "valid"):
            p = data / "pretrain" / folder
            p.mkdir(parents=True)
            np.random.default_rng(19).integers(0, 96, (1024,), dtype=np.uint32).tofile(p / "test.bin")
        (data / "shards_manifest.json").write_text('{"dtype":"uint32"}')
        phase = PhaseSpec("pretrain", 1.0, .001, 32, micro_tokens=16, seq_len=8)
        def new(folder, paged):
            spec = RunSpec(str(tmp_path / folder), str(data), str(data),
                           config(optimizer_paging=paged, embedding_lr_scale=3.),
                           [phase], dtype="float32", schedule="step", seed=101, log_every_steps=1,
                           tensor_stats_every_s=0.0, extra={"mlx_compile": "off"})
            run = LongRun(spec, log=lambda *_: None)
            run.state["phase_total"] = 5
            assert run._source(phase).stream.arrays[0].dtype == np.uint32
            return run
        end = time.monotonic() + 600
        a, b = new("dense", False), new("paged", True)
        a.run_phase(0, end, max_steps=5)
        b.run_phase(0, end, max_steps=3)
        b.save_state()
        c = new("paged", True)
        assert c.try_resume()
        c.run_phase(0, end, max_steps=2)
        identical(a.model.parameters(), c.model.parameters())
        assert a.state["tokens_seen"] == c.state["tokens_seen"] == 160


def test_master_displacements_are_scaled_after_adam():
    with mx.stream(mx.cpu):
        opt = MixedPrecisionAdamW(.01, weight_decay=.1, embedding_lr_scale=3.)
        param = {"embed_tokens": {"weight": mx.full((8, 4), .5, mx.bfloat16)},
                 "block": {"weight": mx.full((4, 4), .5, mx.bfloat16)}}
        opt.init(param)
        token = dense = .5
        for lr in (.01, .005):
            opt.learning_rate = lr
            param = opt.apply_gradients(tree_map(mx.ones_like, param), param)
            token -= 3 * lr
            dense = dense * (1 - lr * .1) - lr
            assert mx.allclose(opt.state["embed_tokens"]["weight"]["master"], mx.array(token)).item()
            assert mx.allclose(opt.state["block"]["weight"]["master"], mx.array(dense)).item()


def test_distillation_targets_first_reply_logit():
    from chronos.mlx.training.trainer import _distill_stage_loss
    with mx.stream(mx.cpu):
        cfg = ChronosConfig(**config())
        mx.random.seed(23)
        model = ChronosMLXModel(cfg)
        model.eval()  # freeze stochastic expert masking and depth jitter for both forwards
        ids = mx.array([[5, 6, 7, 8, 0, 0]])
        labels = mx.array([[-100, -100, -100, 8, -100, -100]])
        logits = model(ids, logits_dtype=mx.float32)[0]
        # Only the logit at t=2 differs between student and teacher.
        target = logits + 4.0 * ((mx.arange(6)[None, :, None] == 2) & (mx.arange(96)[None, None, :] == 8))
        teacher = lambda *a, **kw: (target, None, None)
        _distill_stage_loss(model, teacher, ids, labels, temperature=1.)
        t = mx.softmax(target[0, 2])
        s = mx.softmax(logits[0, 2])
        analytic = (t * (mx.log(t) - mx.log(s))).sum().item()
        assert analytic > 0
        assert model._last_stage_metrics["primary"].item() == pytest.approx(analytic, abs=2e-6)


def test_lookup_repeated_ids_accumulate_before_bf16_rounding():
    with mx.stream(mx.cpu):
        ids = mx.zeros((1, 1024), mx.int32)
        weight = mx.ones((3, 4), mx.bfloat16)
        grad = mx.grad(lambda w: _lookup_tokens(w, ids).astype(mx.float32).sum())(weight)
        assert grad.dtype == weight.dtype
        assert grad.tolist() == [[1024] * 4, [0] * 4, [0] * 4]
