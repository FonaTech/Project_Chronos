"""Long-context regression cases that combine packing, recurrence and CE recomputation."""
import json
import os

import numpy as np
import pytest
import torch

from chronos.data.chat_records import write_sft_records
from chronos.data.shards import SFTRecords
from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM


def test_late_assistant_label_survives_both_jsonl_and_packed_shards(tmp_path):
    from pathlib import Path
    from transformers import AutoTokenizer
    from chronos.data.flexible_dataset import StreamingSFTDataset
    tok = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "chronos/assets/tokenizers/general_32k")
    messages = [{"role": "user", "content": "key " * 100}, {"role": "assistant", "content": "APPLE"}]
    path = tmp_path / "chat.jsonl"
    path.write_text(json.dumps({"conversations": messages}) + "\n")
    full, targets = StreamingSFTDataset(str(path), tok, 256)[0]
    ids, labels = StreamingSFTDataset(str(path), tok, 64)[0]
    assert torch.equal(targets[targets != -100], labels[labels != -100])
    assert "APPLE" in tok.decode(labels[labels != -100])
    n = int((targets != -100).nonzero()[-1, 0]) + 1
    write_sft_records(str(tmp_path / "p"), [(full[:n].numpy(), targets[:n].ne(-100).numpy())])
    row, lab = SFTRecords(str(tmp_path)).packed_batch(63, 63)
    np.testing.assert_array_equal(row[0], ids)
    np.testing.assert_array_equal(lab[0], labels)


def config(**overrides):
    kw = dict(architecture_version=3, hidden_size=48, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, kv_latent_dim=12, rope_dim=4, rope_layout="per_head",
              vocab_size=67, max_position_embeddings=128, sliding_window_size=7, prelude_layers=1,
              coda_layers=1, recurrent_depth=3, recurrent_order="block", recurrent_attention_mode="shared_first",
              use_moe=True, num_experts=8, num_experts_per_tok=2, num_shared_experts=1,
              moe_intermediate_size=32, layer_aware_lookahead=True, lambda_cluster_locality=0.3,
              cluster_locality_window=8, lambda_iteration_cluster=0.02, lambda_temporal=0.05,
              reset_router_at_documents=True, temporal_grad_span=5, dropout=0.0, fallback_mask_prob=0.0,
              document_masking=True, ce_chunk_size=11, attention_block_size=8)
    kw.update(overrides)
    return ChronosConfig(**kw)


def batch():
    ids = torch.randint(3, 67, (2, 35), generator=torch.Generator().manual_seed(3))
    ids[:, 9::13] = 0
    labels = ids.clone()
    labels[:, :3] = -100
    labels[1, 27:] = -100
    return ids, labels


def test_masked_torch_chunked_loss_keeps_prefix_isolated():
    cfg = config()
    pt = ChronosForCausalLM(cfg).eval()
    ids, labels = batch()
    with torch.no_grad():
        original = pt(ids, labels=labels)
        changed = ids.clone()
        changed[:, :9] = 5
        other = pt(changed, labels=labels)
        torch.testing.assert_close(original.logits[:, 10:], other.logits[:, 10:])
        fast = pt(ids, labels=labels, loss_only=True)
        assert fast.logits is None
        torch.testing.assert_close(original.loss, fast.loss)
        empty = pt(ids, labels=torch.full_like(labels, -100))
        assert empty.loss.item() == 0


@pytest.mark.parametrize("settings", [{}, {"activation_checkpointing": True}, {
    "activation_checkpointing": True, "recompute_scope": "mlp",
    "mla_upproj_recompute": True, "moe_chunk_tokens": 13,
}])
def test_same_checkpoint_full_training_loss_and_gradients(settings):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.io import mlx_state_to_torch
    from chronos.mlx.training.trainer import _ce_stage_loss
    from chronos.trainer.loss_mixin import chronos_loss_term
    cfg = config(**settings)
    torch.manual_seed(5)
    pt = ChronosForCausalLM(cfg).train()
    ids, labels = batch()
    out = pt(ids, labels=labels, loss_only=True)
    total = chronos_loss_term(pt, out.loss, out.lookahead_probs, cfg, aux_loss=out.aux_loss,
                              input_ids=ids, labels=labels)
    total.backward()
    # M5 can lower FP32 matmuls unless the process explicitly requests full precision.
    device = mx.default_device() if os.getenv("MLX_ENABLE_TF32") == "0" else mx.cpu
    with mx.stream(device):
        mm = ChronosMLXModel.from_chronos_pytorch(pt, cfg, dtype="float32").train()
        val, grads = nn.value_and_grad(mm, _ce_stage_loss)(mm, mx.array(ids.numpy()), mx.array(labels.numpy()))
        mx.eval(val, grads)
        assert val.item() == pytest.approx(total.item(), abs=3e-5)
        mm.update(grads)
        converted = mlx_state_to_torch(mm, cfg)
        for name, p in pt.named_parameters():
            if p.grad is None:
                assert converted[name].abs().max().item() == 0, name
            else:
                torch.testing.assert_close(p.grad, converted[name], atol=4e-6, rtol=5e-4, msg=name)


def test_longrun_validation_uses_chunked_masked_ce():
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.longrun import LongRun
    from chronos.mlx.training.trainer import lm_ce
    cfg = config()
    with mx.stream(mx.cpu):
        mm = ChronosMLXModel(cfg)
        ids, labels = batch()
        x, y = mx.array(ids.numpy()), mx.array(labels.numpy())
        mm.eval()
        ce, _, logits = lm_ce(mm, x, y, aligned=True)
        assert logits is None
        obj = SimpleNamespace(model=mm)
        source = SimpleNamespace(valid_batches=lambda n, size: [(x, y)])
        got = LongRun._validate(obj, source, SimpleNamespace(micro_tokens=128))
        assert got == pytest.approx(ce.item(), abs=1e-6) and not mm.training
