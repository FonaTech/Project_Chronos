"""Invariants at the boundaries of recurrence, training and expert paging."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.model.recurrent import recurrent_auxiliary_state
from chronos.trainer.loss_mixin import (
    chronos_loss_term, cluster_source_probs, collect_dispatch_mask, collect_iteration_router_probs,
)


def tiny(**overrides):
    return ChronosConfig(**(dict(
        architecture_version=3, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
        vocab_size=79, num_experts=6, num_experts_per_tok=2, num_shared_experts=1,
        moe_intermediate_size=48, recurrent_depth=4, prelude_layers=1, coda_layers=1,
        kv_latent_dim=12, rope_dim=4, rope_layout="per_head", sliding_window_size=8, dropout=0.0,
        max_position_embeddings=128, num_key_value_heads=2, lambda_cluster_locality=0.3,
        cluster_locality_mass="dispatch", fallback_mask_prob=0.0, recurrent_order="block",
        recurrent_attention_mode="shared_first", recurrent_later_topk=1, router_scope="shared",
        adaptive_halting=False,
    ) | overrides))


@pytest.fixture(scope="module", autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_act_rounding_and_trained_flags_survive_checkpoint_resolution(tmp_path):
    import json
    from pathlib import Path
    from chronos.model.checkpoint import save_checkpoint_config, chronos_config_from_checkpoint

    project = tmp_path / "project.json"
    project.write_text(json.dumps(dict(embedding_scale=16, lambda_lookahead_current=0.5,
                                       num_shared_experts=2, recurrent_enabled=True,
                                       adaptive_halting=True, lambda_page_budget=0.05)))
    model = tmp_path / "m.pth"
    model.touch()
    cfg = tiny(recurrent_enabled=False, num_shared_experts=0)
    sidecar = Path(save_checkpoint_config(str(model), cfg))
    new, _ = chronos_config_from_checkpoint(str(model), str(project))
    assert new.recurrent_accumulation == "float32"
    raw = json.loads(sidecar.read_text())
    for k in ("embedding_scale", "recurrent_accumulation", "lambda_lookahead_current", "lambda_page_budget"):
        del raw["config"][k]
    sidecar.write_text(json.dumps(raw))
    old, _ = chronos_config_from_checkpoint(str(model), str(project))
    assert old.recurrent_accumulation == "model" and old.embedding_scale == 1
    assert not old.recurrent_enabled and not old.adaptive_halting and old.num_shared_experts == 0
    assert old.lambda_lookahead_current == old.lambda_page_budget == 0
    upgraded, _ = chronos_config_from_checkpoint(str(model), overrides=dict(recurrent_accumulation="float32"))
    assert upgraded.recurrent_accumulation == "float32"
    with pytest.raises(ValueError, match="recurrent_accumulation"):
        tiny(recurrent_accumulation="unknown")


@pytest.mark.parametrize("step,fixed", [(.25, False), (.8984375, False), (1., True), (.25, True)])
def test_half_precision_recurrent_update_against_fp64(step, fixed):
    from chronos.model.recurrent import RecurrentController
    cfg = tiny(recurrent_dt_min=step if fixed else .05, recurrent_dt_max=step if fixed else 1.,
               recurrent_dt_init=step)
    generator = torch.Generator().manual_seed(9)
    x, y = [torch.randn(65536, generator=generator).bfloat16() for _ in range(2)]
    exact = ((1-step) * x.double() + step * y.double()).bfloat16()
    ctrl = RecurrentController(cfg).bfloat16()
    assert torch.equal(ctrl.contract(x, y, 0), exact)
    if fixed:
        ctrl.step_size(0).backward()
        assert torch.count_nonzero(ctrl.step_sizes.grad) == 0
    legacy = RecurrentController(tiny(recurrent_accumulation="model", recurrent_dt_init=step)).bfloat16()
    old = legacy.contract(x, y, 0)
    assert torch.equal(old, x + step * (y - x)) and not torch.equal(old, exact)

    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.recurrent import RecurrentControllerMLX
    with mx.stream(mx.cpu):
        control = RecurrentControllerMLX(cfg)
        control.step_sizes = control.step_sizes.astype(mx.bfloat16)
        a, b, goal = [mx.array(t.float().numpy()).astype(mx.bfloat16) for t in (x, y, exact)]
        result = control.contract(a, b, 0, cfg)
        assert mx.array_equal(result, goal).item()
        if fixed:
            def integration(sizes):
                control.step_sizes = sizes
                return control.contract(a, b, 0, cfg).astype(mx.float32).sum()
            assert not mx.any(mx.grad(integration)(control.step_sizes) != 0).item()


@pytest.mark.parametrize("fp32, expected", [(True, 0.25), (False, 0.)])
def test_act_weighted_states_round_once_unless_legacy(fp32, expected):
    # In BF16, the first two terms 256 + 0.25 round to 256.
    values = [1024., 1., -512.]
    states = [torch.full((1, 1, 1), x, dtype=torch.bfloat16) for x in values]
    result, info = recurrent_auxiliary_state(states, [torch.tensor([[.25]])] * 3,
                                            min_depth=1, threshold=.95, fp32_mix=fp32)
    assert result.item() == expected
    assert info.halting_probs.dtype == torch.float32 and info.depth_used.item() == 2.25
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.recurrent import auxiliary_state
    states = [mx.full((1, 1, 1), v, dtype=mx.bfloat16) for v in values]
    mixed, diag = auxiliary_state(states, [mx.array([[.25]])] * 3, 1, .95, fp32_mix=fp32)
    assert mixed.item() == expected
    assert diag["halting_probs"].dtype == mx.float32 and diag["depth_used"].item() == 2.25


def test_new_trainer_owns_the_master_gradient_hooks():
    from chronos.trainer.precision_training import attach_precision, prepare_torch_training

    model = torch.nn.Linear(4, 2, bias=False)
    make_opt = lambda m: torch.optim.SGD(m.parameters(), lr=0.1)
    _, old, _ = prepare_torch_training(model, make_opt, "cpu", "bf16")
    new = make_opt(model)
    attach_precision(model, new, "cpu", "bf16")
    attach_precision(model, new, "cpu", "bf16")
    model(torch.ones(3, 4, dtype=torch.bfloat16)).sum().backward()
    assert old.param_groups[0]["params"][0].grad is None
    master = new.param_groups[0]["params"][0]
    torch.testing.assert_close(master.grad, torch.full_like(master, 3.0))
    assert model.weight.grad is None


@pytest.mark.parametrize("order", ["layer", "block"])
@pytest.mark.parametrize("mode", ["shared_first", "per_iteration", "first_only"])
def test_checkpoint_replay_preserves_dispatch_and_gradients(order, mode):
    """Two outstanding graphs expose reads of another forward's routing state."""
    def run(recompute):
        torch.manual_seed(15)
        cfg = tiny(recurrent_order=order, recurrent_attention_mode=mode, activation_checkpointing=recompute,
                   dropout=0.1, fallback_mask_prob=0.2, cluster_input_detach=True)
        model = ChronosForCausalLM(cfg).train()
        losses = []
        for size in (9, 11):
            ids = torch.randint(1, cfg.vocab_size, (2, size))
            result = model(ids, labels=ids)
            losses.append(chronos_loss_term(model, result.loss, result.lookahead_probs, cfg,
                                           aux_loss=result.aux_loss, input_ids=ids, labels=ids))
        probs = collect_iteration_router_probs(model)
        support = collect_dispatch_mask(model, probs)
        mass = cluster_source_probs(model, cfg, probs)
        assert torch.equal(mass > 0, support)
        torch.testing.assert_close(mass.sum(-1), torch.ones_like(mass[..., 0]))
        assert support.sum(-1)[0, 0].tolist() == [2, 2, 1, 1, 1, 2, 1, 1, 1, 2]
        for start in (1, 5):
            assert not (support[:, :, start+1:start+4] & ~support[:, :, start:start+1]).any()
        sum(losses).backward()
        after = collect_iteration_router_probs(model)
        torch.testing.assert_close(probs, after)
        assert torch.equal(collect_dispatch_mask(model, after), support)
        grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        return torch.stack(losses), support, grads

    a, routes, ref = run(False)
    b, replay, grads = run(True)
    torch.testing.assert_close(a, b)
    assert torch.equal(routes, replay) and ref.keys() == grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], ref[name], atol=2e-6, rtol=3e-5, msg=name)


def test_trajectory_padding_and_zero_increment_are_neutral():
    torch.manual_seed(312)
    xs = [torch.randn(2, 5, 8, requires_grad=True) for _ in range(4)]
    probs = [torch.rand(2, 5, requires_grad=True) for _ in xs]
    keep = torch.tensor([[True, True, True, False, False], [False] * 5])
    opts = dict(min_depth=2, threshold=0.95)
    mixed, padded = recurrent_auxiliary_state(xs, probs, token_mask=keep, **opts)
    short, gold = recurrent_auxiliary_state([x[:1, :3] for x in xs], [p[:1, :3] for p in probs], **opts)
    torch.testing.assert_close(mixed[:1, :3], short)
    keys = ("ponder_cost", "stability_loss", "distill_loss", "contraction")
    for name in keys:
        torch.testing.assert_close(getattr(padded, name), getattr(gold, name))
    sum(getattr(padded, name) for name in keys).backward()
    for x in xs:
        assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad[~keep]) == 0
    _, empty = recurrent_auxiliary_state(xs, probs, token_mask=torch.zeros_like(keep), **opts)
    assert all(getattr(empty, k).item() == 0 for k in keys)
    zero = torch.zeros_like(xs[0], requires_grad=True)
    _, constant = recurrent_auxiliary_state([zero] * 4, probs, **opts)
    constant.contraction.backward()
    assert constant.contraction.item() == 0 and torch.isfinite(zero.grad).all()


def test_layer_order_decodes_with_one_mla_expansion_per_forward():
    cfg = tiny(recurrent_order="layer", mla_decode="expanded", kv_cache_dtype="int8")
    model = ChronosForCausalLM(cfg).eval()
    projections = []
    handle = model.model.layers[2].self_attn.k_nope_proj.register_forward_hook(
        lambda _, xs, _out: projections.append(xs[0].shape[1]))
    def run():
        pre = model(torch.arange(1, 18)[None], use_cache=True)
        out = model(torch.tensor([[27]]), past_key_values=pre.past_key_values, use_cache=True)
        assert len(out.past_key_values) == 4 and len(out.past_key_values[2]) == 1
        return out.logits
    with torch.inference_mode():
        shared = run()
        assert projections == [17, 18]
        projections.clear()
        cfg.mla_upproj_recompute = True
        rebuilt = run()
        assert projections == [17] * 4 + [18] * 4
        torch.testing.assert_close(shared, rebuilt, atol=0, rtol=0)
    handle.remove()


def test_mlx_layer_order_reuses_expanded_mla_only_within_forward(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.kv_quant import entry_nbytes
    with mx.stream(mx.cpu):
        cfg = tiny(recurrent_order="layer", mla_decode="expanded")
        model = ChronosMLXModel(cfg)
        model.eval()
        proj = model.layers[2].self_attn.k_nope_proj
        linear = type(proj).__call__
        projections = []
        def traced(module, x):
            if module is proj:
                projections.append(x.shape[1])
            return linear(module, x)
        monkeypatch.setattr(type(proj), "__call__", traced)
        def run():
            _, _, cache = model(mx.arange(1, 18)[None])
            logits, _, cache = model(mx.array([[27]]), cache=cache)
            assert len(cache) == 4 and entry_nbytes(cache[2]) == 18 * cfg.kv_latent_dim * 4
            return logits
        shared = run()
        assert projections == [17, 18]
        projections.clear()
        cfg.mla_upproj_recompute = True
        rebuilt = run()
        assert projections == [17] * 4 + [18] * 4
        assert mx.array_equal(shared, rebuilt).item()


@pytest.mark.parametrize("dtype", ["auto", "int8"])
def test_swa_storage_releases_prefill_and_mla_has_one_cache_per_layer(dtype):
    from chronos.model.kv_quant import QuantizedKV, entry_nbytes
    torch.manual_seed(0)
    cfg = tiny(kv_cache_dtype=dtype)
    model = ChronosForCausalLM(cfg).eval()
    with torch.no_grad():
        ids = torch.randint(1, cfg.vocab_size, (1, 64))
        cached = model(ids, use_cache=True).past_key_values
        assert len(cached) == cfg.num_hidden_layers
        assert cached[0][0].shape[1] == ids.shape[1]
        assert cached[0][0].shape[-1] == cfg.kv_latent_dim
        for index in (1, 3):
            entry = cached[index]
            assert entry[0].shape[1] == cfg.sliding_window_size
            backing = sum(a.untyped_storage().nbytes() for b in entry
                          for a in ((b.data, b.scale) if isinstance(b, QuantizedKV) else (b,))
                          if torch.is_tensor(a))
            assert backing == entry_nbytes(entry)
        if dtype == "auto":
            next_id = torch.tensor([[7]])
            step = model(next_id, past_key_values=cached, use_cache=True).logits
            full = model(torch.cat([ids, next_id], dim=1)).logits[:, -1:]
            torch.testing.assert_close(step, full, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("mode", ["shared_first", "per_iteration", "first_only"])
@pytest.mark.parametrize("dtype", ["auto", "int8"])
def test_estimator_counts_real_kv_layout_and_support(mode, dtype):
    from chronos.model.kv_quant import entry_nbytes
    from ui.estimator import ArchConfig, kv_cache_bytes, active_param_bounds
    cfg = tiny(kv_cache_dtype=dtype, kv_quant_group_size=4, mla_cache_rope=True,
               recurrent_attention_mode=mode, recurrent_later_groups=0 if mode == "per_iteration" else 1)
    model = ChronosForCausalLM(cfg).eval()
    arch = ArchConfig.from_config(cfg)
    arch.dtype = "float32"
    with torch.no_grad():
        cached = model(torch.ones((2, 19), dtype=torch.long), use_cache=True).past_key_values
    assert sum(entry_nbytes(kv) for kv in cached) == kv_cache_bytes(arch, 19, 2)
    assert sum(len(layer.mlp.iteration_topk_indices) for layer in model.model.layers) == cfg.virtual_num_hidden_layers
    lower, upper = active_param_bounds(arch)
    assert lower == upper
    arch.router_scope = "per_iteration"
    additional = (cfg.recurrent_depth - 1) * (cfg.recurrent_later_groups or cfg.recurrent_groups)
    assert active_param_bounds(arch)[1] == lower + additional * 3 * cfg.hidden_size * cfg.moe_intermediate_size


def test_lazy_torch_allocates_only_trunk_and_shared_experts(tmp_path):
    from chronos.model.checkpoint import load_checkpoint_state_dict
    from chronos.model.moe_chronos import LazyExpertPlaceholder
    cfg = tiny()
    full = ChronosForCausalLM(cfg)
    lazy = ChronosForCausalLM(cfg, lazy_experts=True)
    assert all(isinstance(e, LazyExpertPlaceholder) for l in lazy.model.layers for e in l.mlp.experts)
    assert set(lazy.state_dict()) == {k for k in full.state_dict() if ".mlp.experts." not in k}
    for modern in (True, False):
        path = tmp_path / f"{modern}.pth"
        torch.save(full.state_dict(), path, _use_new_zipfile_serialization=modern)
        sd = load_checkpoint_state_dict(path, mmap=True)
        lazy.load_state_dict({k: v for k, v in sd.items() if k in lazy.state_dict()})
        torch.testing.assert_close(lazy.model.embed_tokens.weight, full.model.embed_tokens.weight)


def test_paging_uses_all_microbatches_and_weights_misses(tmp_path):
    from chronos.trainer.paged_store import PagedTrainingController
    cfg = tiny(training_paging=True, offload_working_set_experts=1, optimizer_page_dir=str(tmp_path))
    # Known selection: two real tokens and a padded third token. Only expert 0 is hot.
    moe = SimpleNamespace(norm_topk_prob=True)
    backbone = SimpleNamespace(layers=[SimpleNamespace(mlp=moe)])
    model = torch.nn.Module()
    model.model = backbone
    pager = PagedTrainingController(model, cfg)
    pager._masks = [torch.tensor([True, False, False, False, False, False])]
    for scores, commit in [([0.1, 0.9], False), ([0.7, 0.3], True)]:
        moe.iteration_router_probs = [torch.tensor([[scores + [0.] * 4] * 2 + [[0., 0., 1., 0., 0., 0.]]])]
        moe.iteration_topk_indices = [torch.tensor([[[0, 1], [0, 1], [2, 3]]])]
        pager.observe(token_mask=torch.tensor([[True, True, False]]), commit=commit)
    stats = pager.stats()
    assert stats["paged_steps"] == 1 and stats["route_tokens"] == stats["cold_route_tokens"] == 4
    assert stats["fallback_weight_mass"] == pytest.approx(0.6)
    assert pager._masks[0].nonzero().flatten().tolist() == [1]


@pytest.mark.parametrize("stage", ["pretrain", "sft", "distill"])
def test_unequal_supervised_lengths_and_final_partial_update(stage):
    from chronos.trainer.chronos_trainer import ChronosTrainer
    from chronos.trainer.sft_trainer import ChronosSFTTrainer
    from chronos.trainer.distill_trainer import ChronosDistillTrainer
    # Nonlinear router statistics are objectives of a micro-batch. Isolate CE.
    cfg = tiny(use_moe=False, num_hidden_layers=3, recurrent_later_topk=0, recurrent_depth=3,
               lambda_cluster_locality=0.0, recurrent_distill_coef=0.0, recurrent_stability_coef=0.0)
    torch.manual_seed(27)
    x = torch.randint(3, 79, (2, 10))
    y = x.clone()
    y[0, 2:] = -100

    def run(accum, rows):
        torch.manual_seed(121)
        args = SimpleNamespace(device="cpu", dtype="float32", seed=121, learning_rate=0.002,
                               grad_clip=0.0, cpu_threads=2, accumulation_steps=accum)
        if stage == "pretrain":
            t = ChronosTrainer(cfg, args)
        elif stage == "sft":
            t = ChronosSFTTrainer(ChronosForCausalLM(cfg), cfg, args, None)
        else:
            t = ChronosDistillTrainer(ChronosForCausalLM(cfg), ChronosForCausalLM(cfg), cfg, args, None)
        for step, row in enumerate(rows, 1):
            t.train_step(x[row], y[row], step, len(rows))
        assert t._pending_micro == 0
        state = t.optimizer.state[t.model.model.embed_tokens.weight]
        assert int(state["step"]) == 1
        return state["exp_avg"], t.model.model.embed_tokens.weight.detach()

    mean, weights = run(1, [slice(None)])
    split, split_weights = run(3, [slice(0, 1), slice(1, 2)])
    torch.testing.assert_close(split, mean, atol=5e-7, rtol=1e-4)
    torch.testing.assert_close(weights, split_weights, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("stage", ["dpo", "orpo"])
def test_preference_accumulation_weights_pairs_and_flushes(stage):
    from chronos.trainer.dpo_trainer import ChronosDPOTrainer
    from chronos.trainer.orpo_trainer import ChronosORPOTrainer
    cls = ChronosDPOTrainer if stage == "dpo" else ChronosORPOTrainer
    cfg = tiny(use_moe=False, lambda_cluster_locality=0, recurrent_distill_coef=0,
               recurrent_stability_coef=0, recurrent_later_topk=0)
    torch.manual_seed(912)
    batch = {}
    for side in ("chosen", "rejected"):
        ids = torch.randint(3, cfg.vocab_size, (3, 10))
        batch["x_" + side], batch["y_" + side] = ids[:, :-1], ids[:, 1:]
        batch["mask_" + side] = (torch.arange(9)[None, :] < torch.tensor([[3], [6], [9]])).int()

    def run(slices):
        torch.manual_seed(124)
        args = SimpleNamespace(device="cpu", dtype="float32", learning_rate=.001,
                               cpu_threads=2, grad_clip=0., accumulation_steps=4)
        trainer = cls(ChronosForCausalLM(cfg), cfg, args, None)
        for step, row in enumerate(slices, start=1):
            trainer.train_step({k: v[row] for k, v in batch.items()}, step, len(slices))
        assert trainer._pending_micro == 0
        state = trainer.optimizer.state[trainer.model.model.embed_tokens.weight]
        assert state["step"].item() == 1
        return state["exp_avg"]

    torch.testing.assert_close(run([slice(None)]), run([slice(0, 2), slice(2, 3)]),
                               rtol=1e-4, atol=2e-7)


def test_router_anchor_has_live_gradient_and_masks_padding():
    from chronos.trainer.loss_mixin import router_kl_anchor
    from chronos.model.temporal_loss import real_token_mask_torch
    torch.manual_seed(459)
    model = ChronosForCausalLM(tiny(lambda_router_anchor=.25))
    ids = torch.randint(3, 79, (2, 7))
    labels = torch.full_like(ids, -100)
    labels[0, 2:4] = ids[0, 2:4]
    keep = real_token_mask_torch(labels, aligned=True)
    assert keep.sum(1).tolist() == [5, 0]
    out = model(ids, token_mask=keep)
    router = collect_iteration_router_probs(model, with_grad=True)
    reference = torch.full_like(router.mean(2), 1 / router.size(-1))
    reference.requires_grad_()
    metrics = {}
    kw = dict(aux_loss=out.aux_loss, input_ids=ids, token_mask=keep)
    zero = out.logits.sum() * 0
    anchored = chronos_loss_term(model, zero, None, model.config, router_ref=reference, metrics=metrics, **kw)
    plain = chronos_loss_term(model, zero, None, model.config, **kw)
    expected = router_kl_anchor(router.mean(2)[:1, :5], reference[:1, :5], .25)
    torch.testing.assert_close(metrics["anchor"], expected)
    torch.testing.assert_close(anchored - plain, expected)
    (anchored - plain).backward()
    assert reference.grad is None
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())


def test_distillation_only_uses_predictions_with_a_next_target():
    from chronos.trainer.distill_trainer import ChronosDistillTrainer, distillation_kl
    torch.manual_seed(38)
    cfg = tiny(dropout=0., recurrent_depth_jitter=0., fallback_mask_prob=0.)
    student = ChronosForCausalLM(cfg)
    teacher = ChronosForCausalLM(cfg)
    args = SimpleNamespace(device="cpu", dtype="float32", learning_rate=.002,
                           cpu_threads=2, grad_clip=0., accumulation_steps=1, temperature=1.)
    trainer = ChronosDistillTrainer(student, teacher, cfg, args, None)
    ids = torch.tensor([[5, 6, 7, 8, 0, 0]])
    labels = torch.tensor([[-100, -100, -100, 8, -100, -100]])
    with torch.no_grad():
        expected = distillation_kl(student(ids).logits[:, 2:3], teacher(ids).logits[:, 2:3], T=1.)
    assert trainer.train_step(ids, labels, 1, 1)["kd"] == pytest.approx(expected.item(), abs=2e-6)


def test_embedding_schedule_config_sidecar_and_legacy(tmp_path):
    import argparse
    from chronos.trainer.stage_utils import add_topology_args, build_pretrain_config, topology_overrides_from_args
    from chronos.model.checkpoint import save_state_dict_with_config, chronos_config_from_checkpoint

    for field in ("embedding_scale", "embedding_lr_scale"):
        for invalid in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=field):
                tiny(**{field: invalid})
    parser = argparse.ArgumentParser()
    add_topology_args(parser, defaults=True)
    legacy = build_pretrain_config(parser.parse_args([]))
    assert legacy.embedding_scale == legacy.embedding_lr_scale == 1 and legacy.architecture_version == 2
    args = parser.parse_args(["--architecture_version", "3", "--router_scope", "shared",
                              "--embedding_scale", "16", "--embedding_lr_scale", "3",
                              "--lookahead_input_detach", "--recurrent_dt_param", "sigmoid"])
    cfg = build_pretrain_config(args)
    assert (cfg.embedding_scale, cfg.embedding_lr_scale, cfg.router_scope) == (16, 3, "shared")
    assert cfg.lookahead_input_detach and cfg.recurrent_dt_param == "sigmoid"
    args2 = argparse.ArgumentParser()
    add_topology_args(args2)
    assert topology_overrides_from_args(args2.parse_args([])) == {}
    cfg = tiny(embedding_scale=cfg.embedding_scale, embedding_lr_scale=cfg.embedding_lr_scale)
    path = str(tmp_path / "roundtrip.pth")
    save_state_dict_with_config(ChronosForCausalLM(cfg), path, cfg)
    restored, _ = chronos_config_from_checkpoint(path)
    assert (restored.embedding_scale, restored.embedding_lr_scale) == (16, 3)


@pytest.mark.parametrize("paged", [False, True])
def test_per_parameter_lr_and_decay_survive_restore(tmp_path, paged):
    from chronos.trainer.optim_utils import build_configured_optimizer, apply_lr
    cfg = tiny(embedding_lr_scale=3, optimizer_paging=paged, optimizer_page_dir=str(tmp_path))
    model = ChronosForCausalLM(cfg)
    token = model.model.embed_tokens.weight
    assert token is model.lm_head.weight
    loop = model.model.recurrent_controller.loop_embeddings
    with torch.no_grad():
        token.fill_(.5)
        loop.fill_(.5)
    build = lambda: build_configured_optimizer(model, cfg, lr=.001, weight_decay=.1)
    opt = build()
    for i, lr in enumerate((.01, .005)):
        apply_lr(opt, lr)
        before, previous = token.detach().clone(), loop.detach().clone()
        token.grad, loop.grad = torch.ones_like(token), torch.ones_like(loop)
        opt.step()
        torch.testing.assert_close(token, before - 3 * lr)
        torch.testing.assert_close(loop, previous * (1 - .1 * lr) - lr)
        if i == 0:
            snapshot = opt.state_dict()
            opt = build()
            opt.load_state_dict(snapshot)


def test_cpu_paging_preserves_master_bits_and_optimizer_identity(tmp_path):
    from chronos.trainer.chronos_trainer import ChronosTrainer
    cfg = tiny(training_paging=True, max_resident_experts=2, optimizer_page_dir=str(tmp_path),
               activation_checkpointing=True)
    args = SimpleNamespace(device="cpu", seed=123, dtype="bfloat16", cpu_threads=2,
                           accumulation_steps=2, learning_rate=.002, grad_clip=1.0)
    trainer = ChronosTrainer(cfg, args)
    pages = [p for k, p in trainer.model.named_parameters() if ".experts." in k]
    masters = trainer.optimizer.chronos_masters.master_of
    initial = sum(x.numel() for x in pages)
    for step in range(1, 4):
        x = torch.randint(2, 79, (2, 9))
        trainer.train_step(x, x, step, 3)
        assert sum(x.numel() for x in pages) == initial // 3
        assert sum(masters[id(p)].numel() for p in pages) == initial // 3
    pager = trainer.paged_training
    from chronos.model.checkpoint import save_state_dict_with_config
    path = str(tmp_path / "paged.pth")
    save_state_dict_with_config(trainer.model, path, cfg, half=False)
    assert sum(x.numel() for x in pages) == initial // 3
    assert sum(masters[id(p)].numel() for p in pages) == initial // 3
    exported = torch.load(path, map_location="cpu", weights_only=True)
    pager.materialize_all()
    for key, tensor in trainer.model.state_dict().items():
        assert torch.equal(exported[key], tensor)
    saved = [masters[id(p)].detach().clone() for p in pages]
    for _ in range(2):
        pager.masks_for_forward("cpu")
        pager.weight_store.clear_memory()
        pager.materialize_all()
        for expected, p in zip(saved, pages):
            assert torch.equal(masters[id(p)], expected)
            assert torch.equal(p, expected.bfloat16())
    assert pager.stats()["weight_store"]["loads"] > 0


def test_torch_resume_preserves_paged_masters_choices_and_final_short_update(tmp_path):
    from chronos.model.kernel import load_resume_state, restore_training_state
    from chronos.trainer.chronos_trainer import ChronosTrainer
    cfg = tiny(training_paging=True, max_resident_experts=2, optimizer_page_dir=str(tmp_path),
               activation_checkpointing=True, dropout=.1, recurrent_depth_jitter=.4)
    args = SimpleNamespace(device="cpu", seed=123, dtype="bfloat16", cpu_threads=2,
                           epochs=1, accumulation_steps=2, learning_rate=.002, grad_clip=1.0,
                           log_interval=100, save_interval=1, save_dir=str(tmp_path))
    first = ChronosTrainer(cfg, args)
    x = torch.arange(30).reshape(3, 10) + 3
    batches = [(a, a) for a in (x, x.flip(-1), x.roll(2, dims=-1))]
    for step, (a, b) in enumerate(batches[:2], 1):
        first.train_step(a, b, step, 3)
    first._save(0, 2)
    resume = load_resume_state(str(tmp_path / "chronos_32_moe_resume.pth"))
    assert all(v.numel() for v in resume["model"].values())
    assert all(v.numel() and v.dtype == torch.float32 for v in resume["masters"].values())
    assert any(not p.numel() for p in first.model.parameters())
    expected_loss = first.train_step(*batches[-1], 3, 3)
    second = ChronosTrainer(cfg, args)
    restore_training_state(resume, model=second.model, optimizer=second.optimizer, scaler=second.scaler)
    assert any(not p.numel() for p in second.model.parameters())
    assert second.train_step(*batches[-1], 3, 3) == expected_loss
    for trainer in (first, second):
        trainer.paged_training.materialize_all()
    for (p, a), (q, b) in zip(first.optimizer.chronos_masters.pairs, second.optimizer.chronos_masters.pairs):
        assert torch.equal(p, q) and torch.equal(a, b)

    # A cap above the available batches cannot defer the final short update.
    third = ChronosTrainer(cfg, args)
    third.train_epoch(0, batches, 3, max_steps=100)
    assert third._pending_micro == 0
    third.paged_training.materialize_all()
    for (_, a), (_, b) in zip(first.optimizer.chronos_masters.pairs, third.optimizer.chronos_masters.pairs):
        assert torch.equal(a, b)


def test_mlx_act_masks_fp32_reductions_and_resume_seed():
    import random
    import numpy as np
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.recurrent import RecurrentControllerMLX, auxiliary_state
    from chronos.mlx.training.longrun import token_mask_for
    from chronos.mlx.training.trainer import real_token_mask, _add_grads
    with mx.stream(mx.cpu):
        labels = np.array([[-100] * 6, [-100, 5, 6, -100, -100, -100]])
        mask = token_mask_for(labels)
        assert mask.sum(axis=1).tolist() == [0, 4]
        assert real_token_mask(mx.array(labels), aligned=True).tolist() == mask.tolist()
        torch.manual_seed(11)
        xs = [torch.randn(2, 6, 8) for _ in range(4)]
        ps = [torch.rand(2, 6) for _ in range(4)]
        y, ref = recurrent_auxiliary_state(xs, ps, min_depth=2, threshold=.95, token_mask=torch.tensor(mask))
        actual, terms = auxiliary_state([mx.array(x.numpy()) for x in xs], [mx.array(p.numpy()) for p in ps],
                                        2, .95, token_mask=mx.array(mask))
        np.testing.assert_allclose(np.asarray(actual), y.numpy(), atol=1e-6)
        for key in ("stability_loss", "distill_loss", "contraction", "ponder_loss"):
            assert terms[key].item() == pytest.approx(getattr(ref, "ponder_cost" if key == "ponder_loss" else key).item(),
                                                       abs=1e-6)
        a = _add_grads(None, {"w": mx.array([2], mx.bfloat16)}, weight=2)
        b = _add_grads(a, {"w": mx.array([3], mx.bfloat16)}, weight=7)
        assert b["w"].dtype == mx.float32 and b["w"].item() == 25
        cfg = tiny(recurrent_depth_jitter=1.0, recurrent_strategy="scheduled")
        controller = RecurrentControllerMLX(cfg)
        controller.set_training_progress(100, 100)
        def draws():
            values = []
            for i in range(30):
                with controller.training_step(cfg, i):
                    first = controller.execution_depth(cfg, True)
                    assert controller.execution_depth(cfg, True) == first
                    values.append(first)
            return values
        state = random.getstate()
        values = draws()
        assert len(set(values)) > 1 and draws() == values and random.getstate() == state
        with pytest.raises(ValueError):
            with controller.training_step(cfg, 5):
                raise ValueError
        assert controller._step_depth is None


@pytest.mark.parametrize("later_k", [0, 1])
def test_mlx_compiled_dispatch_replay_and_gradient_parity(later_k):
    import numpy as np
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.compiled import CompiledStep
    from chronos.mlx.training.trainer import _ce_stage_loss, _collect_router_probs, _dispatch_mask
    with mx.stream(mx.cpu):
        cfg = tiny(recurrent_later_topk=later_k, activation_checkpointing=True,
                   cluster_input_detach=True, cluster_locality_mode="segment", document_masking=True)
        mx.random.seed(83)
        m = ChronosMLXModel(cfg)
        m.train()
        eager = nn.value_and_grad(m, _ce_stage_loss)
        step = CompiledStep(m, _ce_stage_loss, mode="on")
        for seed in (1, 2):
            mx.random.seed(seed)
            x = mx.random.randint(4, 79, (2, 12))
            labels = mx.where(mx.arange(12)[None, :] < 9, x, -100)
            reference, gradients = eager(m, x, labels)
            support = _dispatch_mask(m, _collect_router_probs(m))
            mx.eval(gradients, support, reference)
            loss, replay = step(m, x, labels)
            selected = _dispatch_mask(m, _collect_router_probs(m))
            mx.eval(loss, replay, selected)
            assert loss.item() == pytest.approx(reference.item(), abs=2e-6)
            assert mx.array_equal(support, selected).item()
            assert len(m.layers[1].mlp.iteration_cluster_probs) == 4
            assert mx.isfinite(m.layers[1].mlp.iteration_cluster_probs[-1]).all().item()
            for (name, a), (other, b) in zip(tree_flatten(gradients), tree_flatten(replay)):
                assert name == other
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=3e-6, rtol=1e-4, err_msg=name)
        assert step.stats["traces"] == 1 and step.stats["eager"] == 0


@pytest.mark.parametrize("version,specified,expected", [(2, None, 32), (3, None, 8), (3, 15, 15), (3, 32, 32)])
def test_automatic_rotary_width_is_shared_and_old_dimensions_survive(version, specified, expected):
    from ui.estimator import ArchConfig
    opts = dict(architecture_version=version, hidden_size=64, num_attention_heads=4)
    if specified is not None:
        opts["rope_dim"] = specified
    cfg = ChronosConfig(**opts)
    assert cfg.rope_dim == ArchConfig(**opts).rope_dim == expected
    assert ChronosConfig(**cfg.to_dict()).rope_dim == expected


def test_concurrent_demand_joins_a_pending_prefetch_without_double_read(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.expert_store import MLXExpertStore
    cfg = tiny(max_resident_experts=2)
    with mx.stream(mx.cpu):
        store = MLXExpertStore(ChronosMLXModel(cfg), cfg, str(tmp_path))
    page = {i: dict.fromkeys(store._PARAM_NAMES, object()) for i in range(store.num_layers)}
    started, joined = threading.Event(), threading.Event()
    calls = []

    def load(eid):
        calls.append(eid)
        started.set()
        assert joined.wait(5)
        return page

    def request():
        with store._lock:
            with store._lock:
                return store._fetch_to_ram(1)

    original_wait = store._ready.wait

    def notify_join():
        joined.set()
        return original_wait(timeout=5)

    monkeypatch.setattr(store, "_load_from_ssd", load)
    monkeypatch.setattr(store._ready, "wait", notify_join)
    with ThreadPoolExecutor(2) as pool:
        read = pool.submit(store._fetch_to_ram, 1)
        assert started.wait(5)
        reuse = pool.submit(request)
        assert reuse.result(timeout=10) is read.result(timeout=10)
    assert calls == [1] and not store._loading
    assert store.stats()["coalesced_waits"] >= 1


@pytest.mark.parametrize("pages", [1, 2])
def test_mlx_lazy_hot_warm_cap_and_exact_selection_counts(tmp_path, pages):
    import numpy as np
    mx = pytest.importorskip("mlx.core")
    from chronos.lazy_experts import build_mlx_lazy_engine, LazyOptions
    from chronos.mlx.kv_quant import cache_arrays
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.moe import LazyFeedForwardMLX
    torch.manual_seed(921)
    cfg = tiny(max_resident_experts=pages, ram_budget_mb=0.075 * pages)
    model = ChronosForCausalLM(cfg).eval()
    checkpoint = tmp_path / "test.pth"
    torch.save(model.state_dict(), checkpoint)
    with mx.stream(mx.cpu):
        full = ChronosMLXModel.from_chronos_pytorch(model, cfg).eval()
        engine, info = build_mlx_lazy_engine(str(checkpoint), cfg, LazyOptions(paging="cluster"),
                                             cache_root=str(tmp_path / "cache"), dtype="float32")
        try:
            store = engine.store
            assert info["effective_vram_expert_budget"] == info["effective_ram_expert_budget"] == pages
            assert all(isinstance(e, LazyFeedForwardMLX) for l in engine.model.layers for e in l.mlp.experts)
            store.warm_up([0, 1])
            store.prefetch_to_ram([2, 3, 4])
            assert len(set(store._warm) | store.hot_expert_ids()) <= pages
            engine._install_runtime_hooks()
            x = mx.array([[4, 5, 9, 11, 15, 21, 7, 6, 7, 8, 5]])
            y, _, cache = full(x)
            out, _, kv = engine.model(x, available_expert_masks=engine._build_avail_masks(None), logits_to_keep=1)
            mx.eval(y, out, cache_arrays(kv))
            np.testing.assert_allclose(np.asarray(out), np.asarray(y[:, -1:]), atol=2e-6, rtol=2e-5)
            assert [a.shape for a in cache_arrays(cache)] == [a.shape for a in cache_arrays(kv)]
            ids = [t for l in engine.model.layers for t in l.mlp.iteration_topk_indices]
            expected = sum(len(set(t.reshape(-1).tolist())) for t in ids)
            stats = engine._runtime_stat_fields()
            assert stats["expert_selection_hits"] + stats["expert_selection_misses"] == expected
            assert max(len(set(t.reshape(-1).tolist())) for t in ids) > pages
            assert 0 < stats["peak_dispatch_pages"] <= pages
            assert store.stats()["peak_resident_pages"] <= pages
            assert set(store._warm) >= store.hot_expert_ids()
        finally:
            engine.stop()


@pytest.mark.parametrize("order,shared,mode", [
    ("layer", True, "shared_first"),
    ("block", True, "shared_first"),
    ("block", False, "per_iteration"),
])
def test_all_parameter_gradients_match_between_backends(order, shared, mode):
    """Compare every derivative, including the ACT mixture, tied head and routers."""
    import numpy as np
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from chronos.mlx.training.io import mlx_state_to_torch
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.trainer import _ce_stage_loss

    torch.manual_seed(123)
    cfg = tiny(activation_checkpointing=True, cluster_input_detach=True,
               cluster_locality_mode="segment", lookahead_input_detach=True,
               lambda_lookahead_current=.18 if shared else 0., layer_aware_lookahead=order == "block",
               lambda_page_budget=.06, page_budget_experts=3,
               document_masking=True, reset_router_at_documents=True,
               embedding_scale=7.5, adaptive_halting=True, depth_schedule="adaptive",
               recurrent_dt_param="sigmoid", ce_chunk_size=8, recurrent_order=order,
               router_scope="shared" if shared else "per_iteration", recurrent_attention_mode=mode)
    model = ChronosForCausalLM(cfg).train()
    x = torch.randint(4, 79, (3, 15))
    x[0, 4] = x[1, 5] = x[0, 10] = 0
    x[1, 10:] = 0
    labels = x.clone()
    labels[1, 10:] = labels[0, :2] = labels[2, :] = -100
    with mx.stream(mx.cpu):
        other = ChronosMLXModel.from_chronos_pytorch(model, cfg)
        other.train()
        a, b = [mx.array(t.numpy().astype(np.int32)) for t in (x, labels)]
        val, grads = nn.value_and_grad(other, _ce_stage_loss)(other, a, b)
        mx.eval(val, grads)
        # Reuse the checkpoint key mapping for the matching gradient tree.
        other.update(grads)
        actual = mlx_state_to_torch(other, cfg)

    result = model(x, labels=labels, loss_only=True)
    loss = chronos_loss_term(model, result.loss, result.lookahead_probs, cfg,
                             aux_loss=result.aux_loss, input_ids=x, labels=labels)
    loss.backward()
    assert val.item() == pytest.approx(loss.item(), abs=2e-6)
    for key, param in model.named_parameters():
        expected = param.grad if param.grad is not None else torch.zeros_like(param)
        torch.testing.assert_close(actual[key], expected, atol=1e-6, rtol=1e-4, msg=key)


@pytest.mark.parametrize("scope", ["block", "mlp"])
def test_bf16_checkpoint_packs_keep_router_vjp_in_order(scope):
    """Mixed hidden BF16 / scores FP32 / selection int32 expose missing VJPs."""
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.compiled import CompiledStep
    from chronos.mlx.training.trainer import _ce_stage_loss
    mx.random.seed(92)
    cfg = tiny(cluster_input_detach=True, cluster_locality_mode="segment", document_masking=True,
               recurrent_order="layer", recompute_scope=scope, fallback_mask_prob=0.08)
    model = ChronosMLXModel(cfg)
    model.set_dtype(mx.bfloat16)
    model.train()
    ids = mx.random.randint(4, 79, (2, 12))
    labels = mx.where(mx.arange(12)[None, :] < 9, ids, -100)

    def run(checkpoint):
        cfg.activation_checkpointing = checkpoint
        mx.random.seed(111)
        step = CompiledStep(model, _ce_stage_loss, mode="on")
        value, gradients = step(model, ids, labels)
        selected = [t for layer in model.layers for t in layer.mlp.iteration_topk_indices]
        mx.eval(value, gradients, selected)
        assert step.stats["compiled"] == 1 and step.stats["eager"] == 0
        grad = mx.concatenate([t.reshape(-1).astype(mx.float32) for _, t in tree_flatten(gradients)])
        return value.item(), grad, mx.concatenate([t.reshape(-1) for t in selected])

    a, ref, decisions = run(False)
    b, result, replay = run(True)
    assert a == pytest.approx(b, abs=2e-6)
    assert mx.array_equal(decisions, replay).item()
    # Reductions regroup when the graph is partitioned. Compare the norm of
    # the full error to one BF16 machine epsilon times the gradient norm.
    assert float(mx.linalg.norm(ref - result).item()) <= 2**-7 * float(mx.linalg.norm(ref).item())


def test_euler_gradient_and_act_mass_against_closed_form():
    from chronos.model.recurrent import RecurrentController
    cfg = tiny(recurrent_dt_param="sigmoid", recurrent_dt_init=0.19,
               recurrent_dt_min=0.03, recurrent_dt_max=0.8)
    controller = RecurrentController(cfg).double()
    x = torch.tensor([1.2, -0.8, 0.1], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([-0.3, 0.4, 1.7], dtype=torch.float64, requires_grad=True)
    u = torch.tensor([0.3, -0.6, 0.7], dtype=torch.float64)
    h = controller.contract(x, y, 0)
    dx, dy, dlogit = torch.autograd.grad(h @ u, (x, y, controller.step_sizes))
    s = controller.step_sizes[0].sigmoid()
    dt = 0.03 + 0.77 * s
    torch.testing.assert_close(h, (1 - dt) * x + dt * y)
    torch.testing.assert_close(dx, (1 - dt) * u)
    torch.testing.assert_close(dy, dt * u)
    torch.testing.assert_close(dlogit[0], 0.77 * s * (1 - s) * ((y - x) @ u))
    assert dlogit[1].item() == 0

    # The first step is mandatory. One position reaches the threshold on
    # its third pass, the other receives the remaining mass on its fourth.
    states = [torch.full((1, 2, 3), float(t), requires_grad=True) for t in (2, 3, 5, 7)]
    probs = [torch.tensor([v], requires_grad=True) for v in
             ([0.3, 0.9], [0.2, 0.4], [0.8, 0.1], [0.4, 0.1])]
    out, info = recurrent_auxiliary_state(states, probs, min_depth=2, threshold=0.95)
    expected = torch.tensor([[[0.0, 0.2, 0.8, 0.0], [0.0, 0.4, 0.1, 0.5]]])
    torch.testing.assert_close(info.halting_probs, expected.cumsum(-1))
    torch.testing.assert_close(info.depth_used, torch.tensor([[2.8, 3.1]]))
    out.sum().backward()
    for i, state in enumerate(states):
        torch.testing.assert_close(state.grad, expected[:, :, i, None].expand_as(state))
    torch.testing.assert_close(probs[1].grad, torch.tensor([[-6.0, -12.0]]))
    torch.testing.assert_close(probs[2].grad, torch.tensor([[0.0, -6.0]]))


def test_first_use_statistics_ignore_recurrent_revisits():
    pytest.importorskip("mlx.core")
    from chronos.mlx.inference import ChronosMLXInferenceEngine
    engine = object.__new__(ChronosMLXInferenceEngine)
    engine._runtime_stats = engine._new_runtime_stats()
    engine._last_predicted = {5, 7}
    engine._decode_seen = None
    engine._count_choice(7, True)  # prefill
    for events in [[(5, False), (5, True), (3, True), (3, True)], [(5, True), (5, True)]]:
        engine._decode_seen = set()
        for eid, hit in events:
            engine._count_choice(eid, hit)
    stats = engine._runtime_stats
    assert stats["selection_hits"] == 6 and stats["selection_misses"] == 1
    assert stats["decode_first_total"] == 3 and stats["decode_first_hits"] == 2
    assert stats["decode_first_predicted"] == 2
