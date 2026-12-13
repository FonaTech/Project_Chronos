"""The performance harness must reject data leakage and unmatched trials."""
import hashlib
import json

import numpy as np
import pytest

from experiments.recurrent_training.audit_data import exact_matches
from experiments.recurrent_training.compare import compare, context_stats
from experiments.recurrent_training.score import context_pairs, contrast_summary, prefixes
from experiments.recurrent_training.train import validation_rows, verify_audit
from experiments.recurrent_training.transfer import supervised_batches


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_overlap_at_internal_and_final_offsets_and_hash_collision(tmp_path, dtype):
    data = np.arange(96, dtype=dtype)
    path = tmp_path / "train.bin"
    data.tofile(path)
    # Same 8-byte ends as a true match, different interior.
    collision = data[11:43].copy()
    collision[16] += 1
    windows = np.stack([data[:32], data[-32:], collision,
                        np.r_[data[9:37], np.zeros(4, dtype=dtype)]])
    assert exact_matches(windows, [path], dtype) == [0, 1]
    assert exact_matches(windows, [path], dtype, 20) == [0, 1, 3]
    # Only the last possible 20-token subwindow occurs in the training corpus.
    partial = np.r_[np.zeros(12, dtype=dtype), data[-20:]]
    assert exact_matches(partial[None], [path], dtype, 20) == [0]
    assert exact_matches([data[:10], partial, collision], [path], dtype, 20) == [1]


def test_balanced_exclusions_disjoint_windows_and_audit(tmp_path):
    paths = ("shards/pretrain/train/t.bin", "shards/pretrain/valid/a.bin",
             "shards/pretrain/valid/b.bin", "tokenizer/tokenizer.json")
    checked = {}
    for i, name in enumerate(paths):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        (np.arange(2048, dtype=np.uint16) + 3000 * i).tofile(p)
        checked[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    verify_audit(tmp_path, {"checked": checked})
    dev, holdout = (dict(validation_rows(tmp_path, 31, 16, split))
                    for split in ("dev", "confirm"))
    filtered = dict(validation_rows(tmp_path, 31, 16, "confirm",
                    [("dev", "a.bin", 7), ("confirm", "a.bin", 2), ("confirm", "b.bin", 5),
                     ("confirm", "b.bin", 6)]))
    for name in dev:
        assert not np.intersect1d(dev[name], holdout[name]).size
        assert np.unique(holdout[name]).size == holdout[name].size
        assert filtered[name].shape == (14, 32)
    np.testing.assert_array_equal(filtered["a.bin"], np.delete(holdout["a.bin"], 2, 0)[:14])
    extra = tmp_path / "shards/pretrain/train/extra.bin"
    extra.write_bytes(b"new")
    with pytest.raises(ValueError, match="unaudited"):
        verify_audit(tmp_path, {"checked": checked})
    checked[str(extra.relative_to(tmp_path))] = hashlib.sha256(extra.read_bytes()).hexdigest()
    (tmp_path / paths[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_audit(tmp_path, {"checked": checked})


def test_prefix_metric_has_no_visibility_of_next_token_or_previous_document():
    ids = np.array([[4, 5, 4, 5, 0, 4, 5, 4, 5]])
    assert np.flatnonzero(prefixes(ids)).tolist() == [3]


def test_assistant_validation_covers_every_target_once_and_preserves_prompt():
    records = []
    for i, n in enumerate([64, 70, 9, 6, 256, 73, 7]):
        x = np.arange(n, dtype=np.uint16) + 500 * (i + 1)
        # Discontiguous replies and intervening user turns.
        target = (x % 5 == 2) & (np.arange(n) >= 2)
        records.append((x, target, i))
    seen = []
    for rows, x, y in supervised_batches(records, 256, 256):
        assert x.size <= 256 and x.shape == y.shape and x.dtype == y.dtype == np.int32
        for r, i in enumerate(rows):
            seen.append(i)
            ids, keep, _ = records[i]
            np.testing.assert_array_equal(x[r, :len(ids)-1], ids[:-1])
            np.testing.assert_array_equal(y[r, y[r] >= 0], ids[keep])
            assert (y[r, len(ids)-1:] == -100).all()
    assert sorted(seen) == list(range(len(records)))
    with pytest.raises(ValueError, match="exceeds"):
        list(supervised_batches(records, 128, 256))


def test_transfer_loss_matches_direct_scoring_across_padding_and_multiple_turns():
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace
    from experiments.recurrent_training.transfer import answer_scores

    class NextToken:
        config = SimpleNamespace(document_masking=True, max_position_embeddings=128, ce_chunk_size=13)

        def __call__(self, ids, *, segments=None, return_hidden):
            assert return_hidden and segments.shape == ids.shape
            hidden = ((ids + 1)[..., None] == mx.arange(100)).astype(mx.float32)
            return hidden, None, None

        def head_weight(self):
            return 4. * mx.eye(100)

    records = [(np.arange(1, i + 1, dtype=np.uint16), np.arange(i) % 3 == 1, None) for i in (3, 8, 9, 84)]
    with mx.stream(mx.cpu):
        stats = answer_scores(NextToken(), records, 128)
    assert stats["top1"] == stats["top5"] == 1
    assert stats["ce"] == pytest.approx(np.log1p(99 * np.exp(-4.)), abs=2e-6)
    np.testing.assert_array_equal(np.array(stats["totals"])[:, 0], [1, 3, 3, 28])


def test_contrast_swaps_only_histories_within_source_and_scores_ties():
    x = np.arange(8 * 9).reshape(8, 9)
    y = x + 1000
    x[2:4, 4] = 0
    original = x.copy()
    for name, rows, other in context_pairs([("a", x), ("b", y)], 4, 5):
        assert len(rows) == 4 and rows.min() > 0
        assert (rows.min() > 900) == (name == "b")
        np.testing.assert_array_equal(rows[:, 4:], other[:, 4:])
        np.testing.assert_array_equal(rows[[1, 0, 3, 2], :4], other[:, :4])
    np.testing.assert_array_equal(original, x)
    for _, rows, other in context_pairs([("a", x)], 4, 5, fixed_tail=2):
        np.testing.assert_array_equal(rows[:, 2:], other[:, 2:])
        assert not np.any(rows[:, :2] == other[:, :2])
    stats = contrast_summary(np.array([[1.], [0.], [1.], [-1.]]))
    assert stats["pair_accuracy"] == .75 and stats["suffix_accuracy"] == .625


def test_paired_context_resampling_keeps_reciprocal_paragraphs_together():
    def control(gains):
        return dict(prefix=128, continuation=32, fixed_tail=32, data_sha256="constant",
                    pairs=len(gains), mean_gain=np.mean(gains), by_source={"s": dict(pair_gains=gains)})
    a, b = control([-1., 0., 1., 4.]), control([1., 2., 3., 6.])
    result = context_stats([(a, b)], ["s"], draws=200)
    assert result["low_95"]["mean_gain"] == result["high_95"]["mean_gain"] == 2.
    assert result["reference"]["pair_accuracy"] == .625
    assert result["candidate"]["pair_accuracy"] == 1.
    result = context_stats([(a, b), (b, a)], ["s"], draws=200)
    assert result["high_95"]["pair_accuracy"] == result["low_95"]["pair_accuracy"] == 0.
    with pytest.raises(ValueError, match="contexts changed"):
        context_stats([(a, dict(b, fixed_tail=16))], ["s"])


def _trial(folder, *, loss, seed=4, ids="ab", **overrides):
    folder.mkdir()
    steps = "".join(i * 64 + "\n" for i in ids).encode()
    (folder / "steps.sha256").write_bytes(steps)
    common = dict(split="confirm", valid_sha256="equal", seed=seed,
                  weights_sha256=f"weights-{loss}")
    meta = dict(**common, initial_sha256="init", data_sha256=ids, code="abc",
                audit_sha256="audit", matched_data=True, hash_format="token_target_le32",
                params={"total": 84}, steps=len(ids), tokens_per_step=16, micro_tokens=8,
                steps_per_context={"4": len(ids)}, seq_len=4, kept_rows_per_source=2,
                sampler_sha256="sampler", tokenizer_sha256="tokenizer", runner_sha256="runner",
                device="cpu", mlx="1", torch="2", tf32_env="0", curriculum=None,
                compile={"eager": 0}, peak_lr=.001, warmup=.1, peak_mlx_bytes=64,
                step_log_sha256=hashlib.sha256(steps).hexdigest(),
                history=[dict(step=len(ids), tokens=16 * len(ids), data_sha256=ids,
                              train_seconds=3, effective_dt=[.2])])
    (folder / "results.json").write_text(json.dumps(meta | overrides))
    score = dict(**common, columns=["ce", "top1", "top5"],
                 depth={"full": dict(ce=loss, ce_difference_after_reload=0., top1=.25, top5=.5,
                                     routes={}, tokens=8, executed_blocks=3, mean_depth=2,
                                     windows={"s": [[loss, 0, .25], [loss, .5, .75]]})})
    (folder / "score.json").write_text(json.dumps(score))
    return folder


def test_comparison_checks_each_update_coverage_and_wall_schedule(tmp_path):
    a = _trial(tmp_path / "a", loss=2.)
    b = _trial(tmp_path / "b", loss=1.5)
    stats = compare([(a, b)])["candidate_minus_reference"]
    assert stats["mean"]["ce"] == stats["high_95"]["ce"] == -.5
    for i, (args, reason) in enumerate([
        (dict(ids="ac"), "optimizer step 2"),
        (dict(initial_sha256="other"), "initial model"),
        (dict(params={"total": 85}), "parameter counts"),
        (dict(micro_tokens=4), "micro_tokens"),
        (dict(audit_sha256=None), "contamination audit"),
    ]):
        bad = _trial(tmp_path / str(i), loss=1., **args)
        with pytest.raises(ValueError, match=reason):
            compare([(a, bad)])
    with pytest.raises(ValueError, match="duplicate seed"):
        compare([(a, b), (a, b)])
    with pytest.raises(ValueError, match="time-based"):
        compare([(a, b)], wall_tolerance=.01)
    left, right = (_trial(tmp_path / ("timed" + ids), loss=2., ids=ids,
                          budget_seconds=10., training_wall_seconds=t)
                   for ids, t in (("ab", 10.), ("abc", 10.06)))
    assert compare([(left, right)], wall_tolerance=.01)["pairs"][0]["matched_steps"] == 2
    with pytest.raises(ValueError, match="outside tolerance"):
        compare([(left, right)], wall_tolerance=.001)
    (b / "steps.sha256").write_text("changed")
    with pytest.raises(ValueError, match="step log changed"):
        compare([(a, b)])


def test_released_development_records_and_panel_values():
    from reports.recurrent_training_20261213.check import verify
    assert verify() == 87
