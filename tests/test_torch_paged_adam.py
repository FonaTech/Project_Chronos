"""Page granularity, isolation and numerical identity of Torch AdamW."""
from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from chronos.trainer.optim_utils import PagedAdamW


def parameters():
    named = {"model.norm.weight": torch.nn.Parameter(torch.ones(6, dtype=torch.float64))}
    for eid in range(5):
        for proj in ("gate", "up", "down"):
            name = f"model.layers.2.mlp.experts.{eid}.{proj}_proj.weight"
            named[name] = torch.nn.Parameter(torch.randn(4, 6, dtype=torch.float64))
    return named


def paged(named, path):
    return PagedAdamW(named.items(), page_dir=path, page_capacity=1, lr=0.002,
                      weight_decay=0.1, amsgrad=True)


def dense(named):
    return torch.optim.AdamW([dict(params=list(named.values())[1:], weight_decay=0.1),
                              dict(params=[named["model.norm.weight"]], weight_decay=0.0)],
                             lr=0.002, amsgrad=True)


def train(opt, named, step):
    rng = torch.Generator().manual_seed(8600 + step)
    for i, p in enumerate(named.values()):
        # A whole expert can be cold, or individual matrices can be frozen.
        p.grad = (None if step and ((i + step) % 4 == 1 or step % 3 == 0 and i in (4, 5, 6))
                  else torch.randn(p.shape, dtype=p.dtype, generator=rng))
    opt.step()
    opt.zero_grad(set_to_none=True)


def identical(a, b):
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)


def test_page_streaming_sparse_updates_and_immutable_snapshot(tmp_path):
    torch.manual_seed(33)
    a = parameters()
    b = deepcopy(a)
    baseline, opt = dense(a), paged(b, tmp_path)
    for step in range(7):
        train(baseline, a, step)
        train(opt, b, step)
        identical(a, b)
        assert len(opt.state) == 1
        if step == 2:
            snapshot = deepcopy(opt.state_dict())
            assert len(snapshot["chronos_paging"]["expert_pages"]) == 5
            clone = deepcopy(b)
    assert opt.peak_live_expert_state_bytes == 3 * 3 * 4 * 6 * 8
    resumed = paged(clone, tmp_path)
    resumed.load_state_dict(snapshot)
    for step in range(3, 7):
        train(resumed, clone, step)
    identical(a, clone)


def test_same_root_is_a_fresh_run_until_explicit_resume(tmp_path):
    torch.manual_seed(73)
    a = parameters()
    b = deepcopy(a)
    stale = paged(deepcopy(a), tmp_path)
    other = {name: p for name, p in stale._param_by_name.items()}
    train(stale, other, 0)
    stale.state_dict()
    train(dense(a), a, 0)
    train(paged(b, tmp_path), b, 0)
    identical(a, b)


def test_corrupt_or_missing_adam_pages_must_not_reset_moments(tmp_path):
    a = parameters()
    opt = paged(a, tmp_path)
    train(opt, a, 0)
    meta = opt.state_dict()
    env = meta["chronos_paging"]
    page = tmp_path / env["snapshot"] / env["expert_pages"][0]
    page.write_bytes(b"not a torch checkpoint")
    other = paged(a, tmp_path)
    other.load_state_dict(meta)
    with pytest.raises(RuntimeError, match="unreadable optimizer page"):
        train(other, a, 0)
    page.unlink()
    with pytest.raises(FileNotFoundError):
        paged(a, tmp_path).load_state_dict(meta)


def test_import_conventional_optimizer_and_closure(tmp_path):
    torch.manual_seed(85)
    a = parameters()
    baseline = dense(a)
    train(baseline, a, 0)
    b = deepcopy(a)
    opt = paged(b, tmp_path)
    opt.load_state_dict(deepcopy(baseline.state_dict()))
    for optimizer, params in ((baseline, a), (opt, b)):
        def closure():
            loss = sum(x.square().sum() for x in params.values())
            loss.backward()
            return loss
        assert optimizer.step(closure).item() > 0
    identical(a, b)
