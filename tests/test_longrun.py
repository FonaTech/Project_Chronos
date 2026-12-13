"""Time-budgeted MLX run: deterministic resume and data sources."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

mx = pytest.importorskip("mlx.core")


def _tiny_shards(root):
    os.makedirs(os.path.join(root, "pretrain", "train"))
    os.makedirs(os.path.join(root, "pretrain", "valid"))
    rng = np.random.default_rng(0)
    rng.integers(3, 120, 20000).astype(np.uint16).tofile(os.path.join(root, "pretrain", "train", "a.bin"))
    rng.integers(3, 120, 4000).astype(np.uint16).tofile(os.path.join(root, "pretrain", "valid", "a.bin"))


def _spec(run_dir, shards):
    from chronos.mlx.training.longrun import PhaseSpec, RunSpec
    model = dict(architecture_version=3, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                 num_key_value_heads=2, vocab_size=128, num_experts=4, num_experts_per_tok=2,
                 num_shared_experts=1, moe_intermediate_size=64, max_position_embeddings=64,
                 recurrent_depth=3, prelude_layers=1, coda_layers=1, dropout=0.0, fallback_mask_prob=0.0)
    phase = PhaseSpec(name="pretrain", budget_fraction=1.0, peak_lr=1e-3, tokens_per_step=256,
                      micro_tokens=128, seq_len=32, warmup_fraction=0.1)
    return RunSpec(run_dir=run_dir, shards_dir=shards, tokenizer_dir=shards, model_config=model,
                   phases=[phase], budget_hours=1.0, validate_every_s=1e9,
                   checkpoint_every_s=1e9, dtype="float32")


def _train(run, steps):
    import time
    if run.state["phase_total"] is None:
        run.state["phase_total"] = 12          # fixed schedule (skip the throughput probe)
    run.spec.schedule = "steps"                # LR by step, not by wall clock (compile traces take time)
    run.run_phase(0, time.monotonic() + 3600, max_steps=steps)


def test_resume_is_bit_exact(tmp_path):
    """CPU stream: bit-exact.  (GPU reductions are not bitwise deterministic;
    measured straight-vs-resumed 7.5e-9 == straight-vs-straight on M5.)"""
    from mlx.utils import tree_flatten
    from chronos.mlx.training.longrun import LongRun
    shards = str(tmp_path / "shards"); _tiny_shards(shards)
    with mx.stream(mx.cpu):
        straight = LongRun(_spec(str(tmp_path / "a"), shards), log=lambda *_: None)
        _train(straight, 6)
        first = LongRun(_spec(str(tmp_path / "b"), shards), log=lambda *_: None)
        _train(first, 3)
        first.save_state()
        resumed = LongRun(_spec(str(tmp_path / "b"), shards), log=lambda *_: None)
        assert resumed.try_resume() and resumed.state["phase_step"] == 3
        _train(resumed, 3)
    a = dict(tree_flatten(straight.model.parameters()))
    b = dict(tree_flatten(resumed.model.parameters()))
    assert a.keys() == b.keys()
    worst = max(float(mx.abs(a[k] - b[k]).max().item()) for k in a)
    assert worst == 0.0, worst


def test_phase_end_does_not_write_the_pretrain_stream_into_sft(tmp_path):
    """The next phase owns a different generator, even at a checkpoint boundary."""
    from chronos.mlx.training.longrun import LongRun, PhaseSpec
    shards = str(tmp_path / "shards")
    _tiny_shards(shards)
    spec = _spec(str(tmp_path / "run"), shards)
    spec.phases.append(PhaseSpec("sft", .2, .0005, 256, 128, 32, pack_sft=True))
    spec.tensor_stats_every_s = 0
    with mx.stream(mx.cpu):
        pre = LongRun(spec, log=lambda *_: None)
        _train(pre, 1)
        pre.state.update(phase_index=1, phase_step=0, phase_total=None)
        pre.save_state()
        resumed = LongRun(spec, log=lambda *_: None)
        assert resumed.try_resume()
        assert resumed.state["rng"]["pretrain"] == pre._active_source.rng_state()
        assert "sft" not in resumed.state["rng"]


def test_fixed_phase_stays_open_at_deadline_and_resumes_exactly(tmp_path):
    from mlx.utils import tree_flatten
    from chronos.mlx.training.longrun import LongRun
    shards = str(tmp_path / "shards")
    _tiny_shards(shards)

    def make(name, hours):
        spec = _spec(str(tmp_path / name), shards)
        spec.schedule = "step"
        spec.budget_hours = hours
        spec.phases[0].steps = 3
        spec.tensor_stats_every_s = 0.
        return LongRun(spec, log=lambda _line: None)

    with mx.stream(mx.cpu):
        reference = make("reference", 1.)
        final = reference.run()
        assert final["tokens_seen"] == 3 * 256 and reference.optimizer.step.item() == 3
        partial = make("paused", 0.)
        result = partial.run()
        assert result["event"] == "paused" and result["step"] == 0
        assert partial.state["phase_index"] == 0 and partial.state["phase_total"] == 3
        assert not (tmp_path / "paused/chronos_pretrain.pth").exists()
        bad = make("paused", 1.)
        bad.spec.seed += 1
        with pytest.raises(ValueError, match="seed"):
            bad.try_resume()
        changed = make("paused", 1.)
        changed.spec.phases[0].steps = 5
        with pytest.raises(ValueError, match="step budget"):
            changed.try_resume()
        resumed = make("paused", 1.)
        assert resumed.run()["tokens_seen"] == 3 * 256 and resumed.state["phase_index"] == 1
        expected = dict(tree_flatten(reference.model.parameters()))
        actual = dict(tree_flatten(resumed.model.parameters()))
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            assert mx.array_equal(actual[key], value).item(), key


def test_explicit_step_schedule_rejects_time_and_unsafe_smoke_run(tmp_path):
    import json
    from dataclasses import asdict
    from chronos.mlx.training.longrun import LongRun, main
    spec = _spec(str(tmp_path / "run"), str(tmp_path))
    spec.phases[0].steps = 5
    with pytest.raises(ValueError, match="positive integer"):
        LongRun(spec)
    spec.schedule = "step"
    spec.phases[0].steps = 0
    with pytest.raises(ValueError, match="positive integer"):
        LongRun(spec)
    spec.phases[0].steps = 3
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(asdict(spec)))
    checkpoint = tmp_path / "run/checkpoints/latest.state.pkl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"preserve")
    with pytest.raises(SystemExit):
        main(["--spec", str(recipe), "--max-steps", "1"])
    assert checkpoint.read_bytes() == b"preserve"


def test_optimizer_restore_does_not_silently_drop_a_moment(tmp_path):
    from chronos.mlx.training.longrun import LongRun, _optimizer_snapshot, _optimizer_restore
    import pytest
    with mx.stream(mx.cpu):
        run = LongRun(_spec(str(tmp_path / "a"), str(tmp_path)), log=lambda *_: None)
        snap = _optimizer_snapshot(run.optimizer)
        missing = next(k for k in snap["arrays"] if k.endswith(".m"))
        del snap["arrays"][missing]
        with pytest.raises(ValueError, match="optimizer"):
            _optimizer_restore(run.optimizer, run.model, snap)


def test_failed_resume_keeps_model_optimizer_and_original_recipe(tmp_path):
    import pickle
    from pathlib import Path
    from chronos.mlx.training.longrun import LongRun
    shards = str(tmp_path / "shards")
    _tiny_shards(shards)
    folder = tmp_path / "run"
    with mx.stream(mx.cpu):
        spec = _spec(str(folder), shards)
        trainer = LongRun(spec, log=lambda *_: None)
        _train(trainer, 1)
        path = Path(trainer.save_state())
        recipe = (folder / "run_spec.json").read_bytes()
        # Same shapes but a different interpretation of the tied weights.
        other = _spec(str(folder), shards)
        other.model_config["embedding_scale"] = 16
        bad = LongRun(other, log=lambda *_: None)
        with pytest.raises(ValueError, match="embedding_scale"):
            bad.try_resume()
        assert (folder / "run_spec.json").read_bytes() == recipe

        fresh = LongRun(spec, log=lambda *_: None)
        before = fresh.model.embed_tokens.weight
        prior = fresh.optimizer
        assert not mx.array_equal(before, trainer.model.embed_tokens.weight).item()
        payload = pickle.loads(path.read_bytes())
        moment = next(k for k in payload["optimizer"]["arrays"] if k.endswith(".v"))
        source = payload["optimizer"]["arrays"][moment]
        payload["optimizer"]["arrays"][moment] = source.astype(np.float16)
        path.write_bytes(pickle.dumps(payload))
        with pytest.raises(ValueError, match="dtype"):
            fresh.try_resume()
        assert mx.array_equal(fresh.model.embed_tokens.weight, before).item()
        assert fresh.optimizer is prior and fresh.state["phase_step"] == 0
        assert (folder / "run_spec.json").read_bytes() == recipe


def test_compiled_and_recomputed_steps_match_eager_inside_longrun(tmp_path, monkeypatch):
    """Inside the real LongRun loop (accumulation, clipping, AdamW, dropout
    and the cache-miss simulation on), every micro step's gradients with
    ``mx.compile`` and/or activation recomputation equal the eager ones on
    the same weights, batch and RNG state.

    (Whole trajectories are not compared: AdamW's first updates are close to
    sign(g), so FP32 rounding differences of 1e-7 between fused and unfused
    kernels flip tiny components and the weights drift apart by ~lr.)"""
    import random
    from mlx.utils import tree_flatten
    from chronos.mlx.training.compiled import CompiledStep
    from chronos.mlx.training.longrun import LongRun
    monkeypatch.delenv("CHRONOS_MLX_COMPILE", raising=False)
    shards = str(tmp_path / "shards"); _tiny_shards(shards)
    spec = _spec(str(tmp_path / "run"), shards)
    spec.model_config.update(dropout=0.1, fallback_mask_prob=0.2)
    spec.extra = {"mlx_compile": "off"}
    worst = {}
    with mx.stream(mx.cpu):
        run = LongRun(spec, log=lambda *_: None)
        model, plain = run.model, run._micro_step
        compiled = CompiledStep(model, run._loss_fn, mode="on")

        def flat(g):
            return {k: mx.array(v) for k, v in tree_flatten(g)}

        def check(grad_fn, ids, labels):
            seed, state = int(mx.random.randint(0, 2 ** 30, ()).item()), random.getstate()
            variants = {}
            for name, fn, ckpt in (("recompute", grad_fn, True), ("compiled", compiled, False),
                                   ("both", compiled, True)):
                mx.random.seed(seed); random.setstate(state)
                model.config.activation_checkpointing = ckpt
                variants[name] = flat(plain(fn, ids, labels)[1])
            model.config.activation_checkpointing = False
            mx.random.seed(seed); random.setstate(state)
            loss, grads = plain(grad_fn, ids, labels)
            ref = flat(grads)
            norm = sum(float(mx.sum(v * v)) for v in ref.values()) ** 0.5
            for name, g in variants.items():
                err = sum(float(mx.sum((g[k] - ref[k]) ** 2)) for k in ref) ** 0.5 / norm
                worst[name] = max(worst.get(name, 0.0), err)
            return loss, grads

        run._micro_step = check
        _train(run, 3)
    assert compiled.stats["eager"] == 0 and compiled.stats["compiled"] == 12
    assert set(worst) == {"recompute", "compiled", "both"}
    # Separately each is a reordering of the same FP32 sums (measured
    # <= 4e-7 / 1.7e-5).  Together the fused recomputed MLA backward reorders
    # more of them: measured up to 1e-4 relative, while scaling these weights
    # by (1 + 1e-7 * N(0,1)) alone moves the eager gradient by 1.8e-4.  A
    # structural error (a dropped cotangent, a redrawn mask) is >= 1e-1.
    assert worst["recompute"] <= 1e-5 and worst["compiled"] <= 1e-4 and worst["both"] <= 1e-3, worst


def test_task_eval_hook_feeds_validation_and_final_rows(tmp_path):
    """A task extension adds metrics by overriding ``task_eval``; the kernel has none."""
    import json
    from chronos.mlx.training.longrun import LongRun
    shards = str(tmp_path / "shards")
    _tiny_shards(shards)

    class Task(LongRun):
        calls = []

        def task_eval(self, phase_name, n, *, final=False):
            self.calls.append((phase_name, n, final, self.model.training))
            self.write_samples([{"input": "x", "output": "y"}])
            if final:
                raise RuntimeError("boom")                 # logged, never stops the run
            return {"qa_accuracy": 0.5}

    spec = _spec(str(tmp_path / "run"), shards)
    spec.eval_samples, spec.final_eval_samples = 3, 7
    spec.validate_every_s = 0.0                                   # validate after every update
    with mx.stream(mx.cpu):
        base = LongRun(_spec(str(tmp_path / "plain"), shards), log=lambda *_: None)
        assert base.task_eval("pretrain", 3) == {} and base.eval_samples_for("pretrain", final=False) == 0
        run = Task(spec, log=lambda *_: None)
        _train(run, 2)
        final = run._safe_task_eval("pretrain", final=True)
    assert run.calls[0] == ("pretrain", 3, False, False)          # eval mode during the hook
    assert run.calls[-1][1:3] == (7, True) and run.model.training
    assert final["task_eval_error"].startswith("RuntimeError")
    rows = [json.loads(line) for line in open(run.metrics_path, encoding="utf-8")]
    assert any(r.get("event") == "validation" and r.get("qa_accuracy") == 0.5 for r in rows)
    samples = [json.loads(line) for line in open(tmp_path / "run" / "samples.jsonl", encoding="utf-8")]
    assert samples[0]["output"] == "y" and samples[0]["phase"] == "pretrain"


def test_load_spec_resolves_relative_paths_and_rejects_task_keys(tmp_path):
    import json
    from chronos.mlx.training.longrun import load_spec
    recipe = {"run_dir": "run", "shards_dir": "data/shards", "tokenizer_dir": "/abs/tok", "model_config": {},
              "phases": [{"name": "pretrain", "budget_fraction": 1.0, "peak_lr": 1e-3, "tokens_per_step": 8}],
              "extra": {"eval_root": "data/eval"}, "_comment": "ignored"}
    path = tmp_path / "pkg" / "recipe.json"
    path.parent.mkdir()
    path.write_text(json.dumps(recipe), encoding="utf-8")
    spec = load_spec(str(path), budget_hours=2, extra_path_keys=("eval_root",))
    assert spec.shards_dir == str(tmp_path / "pkg" / "data" / "shards") and spec.tokenizer_dir == "/abs/tok"
    assert spec.extra["eval_root"] == str(tmp_path / "pkg" / "data" / "eval") and spec.budget_hours == 2.0
    path.write_text(json.dumps(dict(recipe, bleu_samples=10)), encoding="utf-8")
    with pytest.raises(ValueError, match="bleu_samples"):
        load_spec(str(path))
