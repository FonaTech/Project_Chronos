"""A sampled-token prior must never change the actual expert selection."""
import pytest
import torch

from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.trainer.loss_mixin import current_route_loss, page_budget_loss


@pytest.mark.parametrize("bad", [
    {"lambda_page_budget": -1}, {"page_budget_history": float("nan")},
    {"page_budget_experts": 1}, {"page_budget_experts": 5}, {"lambda_lookahead_current": float("inf")},
])
def test_invalid_page_config(bad):
    with pytest.raises(ValueError):
        ChronosConfig(num_experts_per_tok=2, num_experts=4, **bad)


def test_page_hinge_matches_log_margin_and_ignores_padding_and_document_boundaries():
    # The second layer prefers a cold page, 2. It must compete against
    # the smaller of the two probabilities for the winning set {0, 1}.
    scores = torch.tensor([[[[.58, .40, .02], [.50, .22, .28]]]], requires_grad=True)
    ids = scores.topk(2).indices
    expected = ((scores[0, 0, 1, 2] / scores[0, 0, 1, 1]).log() + .1) / 2
    loss = page_budget_loss(scores, ids, 2, 0)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad[0, 0, 1, 2] > 0 and scores.grad[0, 0, 1, 1] < 0
    assert not scores.grad[0, 0, 0].any()
    assert page_budget_loss(scores, ids, 3, .8).item() == 0
    pair = torch.cat((scores.flip(-1), scores), dim=1)
    chosen = pair.topk(2).indices
    valid = torch.ones((1, 2), dtype=torch.bool)
    split = torch.tensor([[0, 1]])
    torch.testing.assert_close(page_budget_loss(pair, chosen, 2, 10, valid, split), loss)
    assert page_budget_loss(pair, chosen, 2, 10, valid) > loss
    valid[:, 0] = False
    torch.testing.assert_close(page_budget_loss(pair, chosen, 2, 10, valid), loss)
    assert page_budget_loss(pair, chosen, 2, 10, ~torch.ones_like(valid)).item() == 0


def test_current_head_is_causal_and_does_not_train_the_backbone():
    torch.manual_seed(58)
    cfg = ChronosConfig(architecture_version=3, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, vocab_size=73, num_experts=6, num_experts_per_tok=2,
                        num_shared_experts=1, moe_intermediate_size=32, kv_latent_dim=8, rope_dim=4,
                        recurrent_depth=3, prelude_layers=1, coda_layers=1, layer_aware_lookahead=True,
                        embedding_scale=16, lookahead_input_detach=True, dropout=0., fallback_mask_prob=0.)
    net = ChronosForCausalLM(cfg).train()
    ids = torch.tensor([[7, 8, 9, 14], [11, 8, 9, 7]])
    a = net(ids)
    cfg.lambda_lookahead_current = .2
    b = net(ids)
    torch.testing.assert_close(a.logits, b.logits, rtol=0, atol=0)
    torch.testing.assert_close(a.lookahead_probs[:, :, 1:], b.lookahead_probs[:, :, 1:])
    current = b.lookahead_probs[:, :, 0]
    torch.testing.assert_close(current[0, 1:3], current[1, 1:3], rtol=0, atol=0)
    predictor = net.model.lookahead_router
    torch.testing.assert_close(current, predictor.current(net.model.embed_tokens(ids)))
    current_route_loss(net, b.lookahead_probs, cfg, None).backward()
    assert predictor.proj[2].weight.grad[:12].abs().sum() > 0
    assert not predictor.proj[2].weight.grad[12:].any()
    assert net.model.embed_tokens.weight.grad is None
    assert all(x.grad is None for layer in net.model.layers for x in layer.parameters())
