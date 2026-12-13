"""Summation, masking and scaling at the tied input/output table."""
import pytest
import math
import torch
import torch.nn.functional as F

from chronos.model.precision_ops import TokenEmbedding, chunked_lm_loss, lm_head_logits


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mlx_losses_are_invariant_to_a_large_constant_logit(device):
    mx = pytest.importorskip("mlx.core")
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("Metal is not available")
    from chronos.mlx.chunked_ce import chunked_lm_loss as chunked, fused_chunked_ce
    from chronos.mlx.training.trainer import (
        _masked_lm_loss, _masked_lm_loss_aligned, _gather_token_logprobs, draft_exit_kl,
    )
    with mx.stream(mx.gpu if device == "gpu" else mx.cpu):
        hidden = mx.ones((1, 3, 1))
        w = mx.full((7, 1), 2.**25)
        y = mx.array([[1, 2, 6]])
        scores = hidden @ w.T
        expected = math.log(w.shape[0])
        values = [fused_chunked_ce(hidden, w, y, chunk=2), chunked(hidden, w, y, chunk=2),
                  _masked_lm_loss(scores, y), _masked_lm_loss_aligned(scores, y),
                  -_gather_token_logprobs(scores, y).mean()]
        assert mx.stack(values).tolist() == pytest.approx([expected] * 5, abs=3e-7)
        assert draft_exit_kl(scores, mx.zeros_like(scores), None).item() == pytest.approx(0., abs=1.e-7)


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
@pytest.mark.parametrize("attention", ["swa", "mla"])
@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_eight_shared_kv_gradients_preserve_small_terms(backend, attention, precision):
    from experiments.recurrent_training.numerics import shared_adjoint
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        with mx.stream(mx.cpu):
            record = shared_adjoint(backend, attention, precision)
    else:
        record = shared_adjoint(backend, attention, precision)
    assert record["minimum"] == record["expected"] == record["maximum"]
    assert record["different"] == 0 and record["elements"] == 1024


@pytest.mark.parametrize("active", [(0,), (1,), (2,), (0, 2), (0, 1, 2)])
def test_moe_branches_accumulate_all_and_only_used_adjoints(active):
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.checkpointing import split_for_backward

    def loss(x, coeff):
        y = split_for_backward(x, True, 3)
        return sum((y[i] * coeff[i]).astype(mx.float32).sum() for i in active)

    with mx.stream(mx.cpu):
        coeff = mx.array([[1., 2.], [2.**-10, 5.], [-1., 3.]], mx.bfloat16)
        expected = sum(coeff[i].astype(mx.float32) for i in active).astype(mx.bfloat16)
        for fn in (mx.grad(loss), mx.compile(mx.grad(loss))):
            grad = fn(mx.ones((2,), mx.bfloat16), coeff)
            assert mx.array_equal(expected, grad).item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_repeated_token_gradient_accumulates_before_cast(dtype):
    table = TokenEmbedding(7, 4, dtype=dtype)
    ids = torch.ones((128, 64), dtype=torch.long)
    table(ids).sum().backward()
    expected = torch.zeros_like(table.weight)
    expected[1] = ids.numel()
    torch.testing.assert_close(table.weight.grad, expected, rtol=0, atol=0)


def test_full_and_chunked_torch_readout_share_fp32_under_autocast():
    torch.manual_seed(12)
    h = torch.randn(3, 93, 32, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(237, 32) * .08).bfloat16().requires_grad_()
    labels = torch.randint(237, h.shape[:-1])
    labels[1, 4:] = -100
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a = lm_head_logits(h, w, torch.float32)
        assert a.dtype == torch.float32
        full = F.cross_entropy(a.flatten(0, 1), labels.flatten())
        part = chunked_lm_loss(h, w, labels, 9)
    torch.testing.assert_close(full, part)
    for x, y in zip(torch.autograd.grad(part, [h, w]), torch.autograd.grad(full, [h, w])):
        assert (x.float() - y.float()).norm() / y.float().norm() < 5e-4


@pytest.mark.parametrize("low", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_mlx_chunked_loss_scaled_vjp_and_ignored_rows(compiled, low):
    mx = pytest.importorskip("mlx.core")
    from chronos.mlx.chunked_ce import fused_chunked_ce
    with mx.stream(mx.cpu):
        mx.random.seed(15)
        dtype = mx.bfloat16 if low else mx.float32
        h = mx.random.normal((2, 95, 64)).astype(dtype)
        w = (mx.random.normal((211, 64)) * .08).astype(dtype)
        labels = mx.random.randint(0, len(w), h.shape[:-1])
        labels = mx.where(mx.arange(95) < 54, labels, -100)

        def oracle(h, w, targets):
            logits = h.astype(mx.float32) @ w.astype(mx.float32).T
            active = targets != -100
            chosen = mx.take_along_axis(logits, mx.maximum(targets, 0)[..., None], -1)[..., 0]
            return ((mx.logsumexp(logits, -1) - chosen) * active).sum() / mx.maximum(active.sum(), 1)

        def run(loss):
            fn = mx.value_and_grad(lambda x, y, z: -0.73 * loss(x, y, z), argnums=(0, 1))
            return mx.compile(fn) if compiled else fn

        fn = run(lambda x, y, z: fused_chunked_ce(x, y, z, chunk=11))
        ref, gr = run(oracle)(h, w, labels)
        val, grad = fn(h, w, labels)
        assert abs((ref - val).item()) < 2e-6
        for a, b in zip(gr, grad):
            err = mx.sum(mx.square(a.astype(mx.float32) - b.astype(mx.float32)))
            relative = mx.sqrt(err / mx.sum(mx.square(a.astype(mx.float32))))
            assert relative.item() < (5e-4 if low else 3e-6)
        assert not mx.any(grad[0][:, 54:]).item()
        empty, zero = fn(h, w, mx.full(labels.shape, -100, dtype=labels.dtype))
        assert empty.item() == 0 and all(not mx.any(x).item() for x in zero)
