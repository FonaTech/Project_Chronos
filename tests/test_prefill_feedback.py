"""Prefetch requests, resident pages and observed dispatches are distinct."""
from types import SimpleNamespace

import pytest
import torch

from chronos.router.expert_predictor import ExpertPredictor
from chronos.router.intent_classifier import IntentVector
from chronos.router.prefill_scheduler import PrefillScheduler


def test_frequency_fallback_and_candidate_cap():
    predictor = ExpertPredictor(6, 2, vram_capacity=1)
    uniform = torch.full((6,), 1/6)
    predictor.update_frequency([2000, 5])
    assert predictor.predict(IntentVector([uniform, uniform], uniform)).expert_ids == {5}
    before = predictor._frequency.clone()
    predictor.update_frequency([])
    predictor.update_frequency([-1, 99])
    torch.testing.assert_close(before, predictor._frequency)
    # Page 2 ranks highest on average, but never passed the per-layer threshold.
    layers = [torch.tensor([.32, 0, .24, 0, 0, 0]), torch.tensor([0, .31, .24, 0, 0, 0])]
    selected = predictor.predict(IntentVector(layers, sum(layers)/2))
    assert selected.expert_ids == {0} and not selected.fallback
    assert all(mask.tolist() == [True] + [False]*5 for mask in selected.per_layer_masks)
    assert ExpertPredictor(1, 1).predict(IntentVector([torch.zeros(1)], torch.zeros(1))).expert_ids == {0}


def test_prefill_masks_follow_layer_page_budget_and_actual_eviction():
    class Store:
        layer_aware = True
        vram_capacity = 2
        actual = torch.zeros((3, 6), dtype=torch.bool)

        def expert_key(self, li, eid):
            return li, -1, eid

        def prefetch_to_ram(self, ids):
            self.requested = ids

        def promote_to_vram(self, key):
            li, _, eid = key
            self.actual[li, eid] = True

        def vram_availability_masks(self):
            return list(self.actual)

    store = Store()
    scheduler = PrefillScheduler(None, ExpertPredictor(6, 3), store)
    selected = scheduler.prepare(torch.ones((1, 7), dtype=torch.long))
    scheduler.wait()
    assert len(store.requested) == 2
    torch.testing.assert_close(torch.stack(selected.per_layer_masks), store.actual)
    store.actual.zero_()
    assert not torch.stack(scheduler.avail_masks()).any()


def test_prefill_wait_surfaces_worker_io_error_and_retry(tmp_path):
    def fail(_ids):
        raise OSError("short read")
    store = SimpleNamespace(prefetch_to_ram=fail, promote_to_vram=lambda _: True, _capacity=1)
    backbone = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=[1, 2]))])
    scheduler = PrefillScheduler.build(backbone, SimpleNamespace(num_experts=2), store,
                                       classifier_path=str(tmp_path / "missing.pt"))
    assert scheduler.classifier is None and scheduler.predictor.vram_capacity == 1
    x = torch.tensor([[2, 3]])
    scheduler.prepare(x)
    with pytest.raises(RuntimeError, match="prefill expert load failed") as err:
        scheduler.wait()
    assert isinstance(err.value.__cause__, OSError)
    store.prefetch_to_ram = lambda ids: None
    assert len(scheduler.prepare(x).expert_ids) == 1
    scheduler.wait()


@pytest.mark.parametrize("speculative,lazy,n", [(False, False, 1), (False, True, 3), (True, True, 5)])
def test_mlx_scheduler_receives_routes_including_prompt(tmp_path, speculative, lazy, n):
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.inference import ChronosMLXInferenceEngine
    from chronos.mlx.model import ChronosMLXModel
    from chronos.model.config import ChronosConfig

    cfg = ChronosConfig(architecture_version=3, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, vocab_size=73, num_experts=6, num_experts_per_tok=2,
                        num_shared_experts=1, moe_intermediate_size=32, kv_latent_dim=8, rope_dim=4,
                        recurrent_depth=3, prelude_layers=1, coda_layers=1, layer_aware_lookahead=True,
                        recurrent_attention_mode="shared_first", max_resident_experts=2,
                        router_scope="shared", recurrent_later_topk=1, dropout=0., fallback_mask_prob=0.)
    real = set()

    class Audited(ChronosMLXModel):
        def __call__(self, *args, **kwargs):
            output = super().__call__(*args, **kwargs)
            for layer in self.layers:
                for chosen in layer.mlp.iteration_topk_indices:
                    real.update(chosen.reshape(-1).tolist())
            return output

    mx.random.seed(127)
    net = Audited(cfg)
    engine = ChronosMLXInferenceEngine(net, cfg, ssd_dir=str(tmp_path))
    try:
        if lazy:
            engine.setup([0, 1])
        else:
            engine.store.storage_format = "full_dram"
        scheduler = PrefillScheduler.build(net, cfg, engine.store, async_load=False)
        assert scheduler.predictor.num_moe_layers == 4
        collected = []
        scheduler.record_activation = collected.append
        prompt = mx.array([[11, 29, 30, 52, 17, 48]])
        tokens = list(engine.generate(prompt, max_new_tokens=n, temperature=0.0, scheduler=scheduler,
                                      speculative=speculative, gamma=2, eos_token_id=None))
        assert len(tokens) == n
        assert real and collected == [sorted(real)]
        if lazy:
            assert scheduler._current_expert_set is not None
            assert set(torch.stack(scheduler.avail_masks())[0].nonzero().flatten().tolist()) == engine.store.hot_expert_ids()
    finally:
        engine.stop()
