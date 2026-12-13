"""Checks for evaluation on real continuations and the physical KV inventory."""
from __future__ import annotations

import math
import json

import numpy as np
import pytest

from experiments.recurrent_training.compare_transfer import generation, teacher
from experiments.recurrent_training.kv_audit import difference
from experiments.recurrent_training.long_context import cases, clean_span, truncations
from experiments.recurrent_training.length_probe import regroup
from experiments.recurrent_training.transfer import corpus_metric, generate
from experiments.recurrent_training.run_suite import comparisons, completed, load_plan, runs, train_args


def test_curriculum_regroup_keeps_every_next_token_pair_and_row_boundary():
    windows = np.array([np.arange(17), np.arange(40, 57)])
    x, y = regroup(windows, 16)
    for length in [1, 2, 4, 8]:
        a, b = regroup(windows, length)
        np.testing.assert_array_equal(a.reshape(x.shape), x)
        np.testing.assert_array_equal(b.reshape(y.shape), y)
    with pytest.raises(ValueError, match="complete training rows"):
        regroup(windows, 12)


def test_context_truncation_holds_targets_fixed_and_excludes_document_seams():
    assert clean_span(np.array([0, 0])) == (0, 0)
    assert clean_span(np.array([0, 2, 3, 0, 4, 5])) == (1, 3)
    rows = np.array([[0, 1, 2, 3, 4, 0, 5], [1, 2, 3, 4, 5, 6, 0], [2, 0, 1, 0, 3, 0, 4]])
    groups = cases([("example", rows)], [2, 4], 2)
    assert groups[2][0] == [("example", 0), ("example", 1)]
    assert groups[4][0] == [("example", 1)]
    np.testing.assert_array_equal(groups[2][1][1], [3, 4, 5, 6])
    scores = {2: np.zeros((2, 2, 3)), 4: np.ones((1, 2, 3))}
    scores[2][1, :, 0] = (1., 2.)
    row = truncations(groups, scores, 2)["2_to_4"]
    assert row["gain"] == .5 and row["win_fraction"] == 1 and row["shorter"]["tokens"] == 2
    groups[2][1][1, 0] = 14
    with pytest.raises(ValueError, match="changed"):
        truncations(groups, scores, 2)


def test_context_suffix_uses_logits_at_the_preceding_token():
    mx = pytest.importorskip("mlx.core")
    from experiments.recurrent_training.long_context import metrics

    class Next:
        def __call__(self, inputs, **kwargs):
            # Predict i+1 exactly. The first target should never appear in
            # the input to its own prediction.
            return mx.eye(7)[inputs + 1], None, None

        def head_weight(self):
            return 50 * mx.eye(7)

    rows = np.array([[1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5]])
    scores = metrics(Next(), rows, 2, 1, None)
    assert scores.shape == (2, 2, 3) and np.all(scores[:, :, 1:] == 1)


def test_reproduction_plan_pairs_seeds_and_rejects_overwrite(tmp_path):
    payload = dict(seeds=[3, 4], arms={"old": dict(lr=.0015, source="reference"),
                                      "new": dict(lr=.003, source="candidate")},
                   comparisons=[dict(left="old", right="new", allow_dt=True)],
                   steps=100, seq=128, tokens=2048, micro=512, warmup=.05, save_state=True)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(payload))
    settings = load_plan(plan)
    assert [(i, n) for i, n, _ in runs(settings)] == [(3, "old"), (3, "new"), (4, "new"), (4, "old")]
    cmd = train_args(settings, 4, settings["arms"]["old"], tmp_path / "audit")
    assert cmd[cmd.index("--split") + 1] == "confirm" and "--matched-data" in cmd and "--save-state" in cmd
    [(target, args)] = comparisons(settings, tmp_path)
    assert target.name == "old_vs_new.json" and "--allow-dt" in args and args.count("--pair") == 2
    assert args[-2:] == [tmp_path / "old_4", tmp_path / "new_4"]
    with pytest.raises(ValueError, match="incomplete or changed"):
        completed(tmp_path, True, True)
    plan.write_text(json.dumps(dict(payload, wall_seconds=100)))
    with pytest.raises(ValueError, match="one budget"):
        load_plan(plan)


def _test_records(data):
    totals = np.asarray(data, np.float64)
    n, ce, top1, top5 = totals.sum(0)
    return dict(data_sha256="test", records=len(data), columns=["tokens", "nll", "hits1", "hits5"],
                tokens=n, totals=data, ce=ce/n, top1=top1/n, top5=top5/n)


def test_teacher_statistics_resample_pairs_and_weight_actual_labels():
    a = _test_records([[1, 1, 0, 1], [8, 8, 1, 2], [1, 1, 0, 0]])
    b = _test_records([[1, 2, 0, 0], [8, 4, 3, 4], [1, 2, 1, 1]])
    result = teacher([(a, b)], 400)
    assert result["mean"]["ce"] == pytest.approx(-0.2)
    assert result["mean"]["top1_pp"] == pytest.approx(30.)
    assert result["mean"]["ppl_change_percent"] == pytest.approx(math.expm1(-.2) * 100)
    assert result["low_95"]["ce"] < 0 < result["high_95"]["ce"]
    cancelled = teacher([(a, b), (b, a)], 400)
    assert cancelled["low_95"]["ce"] == cancelled["high_95"]["ce"] == 0
    with pytest.raises(ValueError, match="different target counts"):
        teacher([(a, dict(b, totals=b["totals"][::-1][1:] + b["totals"][-1:]))], 200)
    with pytest.raises(ValueError, match="totals do not match"):
        teacher([(a, dict(b, ce=100.0))], 200)


def test_generation_uses_corpus_statistics_and_paired_draws():
    sb = pytest.importorskip("sacrebleu")
    refs = ["这是一个测试", "今天下雨了", "群山环抱村庄。", "地铁就要进站了。"]

    def pack(hyps):
        stats = {}
        result = dict(samples=len(hyps), statistics=stats, sacrebleu=sb.__version__)
        for k, m in (("bleu_zh", sb.metrics.BLEU(tokenize="zh")), ("chrf", sb.metrics.CHRF())):
            result[k], stats[k] = corpus_metric(m, hyps, refs)
        return result

    good = pack(refs)
    weak = pack([refs[0], "", "不是很好", "明天你会来吗"])
    matched = generation([(weak, good)], 400)
    opposed = generation([(weak, good), (good, weak)], 400)
    for k in ("bleu_zh", "chrf"):
        assert matched[k]["candidate"] == pytest.approx(100.0)
        assert matched[k]["reference"] == pytest.approx(weak[k])
        assert matched[k]["mean"] > 0
        assert opposed[k]["low_95"] == opposed[k]["high_95"] == 0
    with pytest.raises(ValueError, match="replay mismatch"):
        generation([(weak, dict(good, chrf=0))], 400)


def test_greedy_never_reads_target_ids_and_keeps_finished_rows_separate(tmp_path):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("sacrebleu")
    from tokenizers import Tokenizer, models

    tok = Tokenizer(models.WordLevel({"a": 0, "<|im_end|>": 1, "答": 2, "错": 3, "b": 4}, unk_token="a"))
    (tmp_path / "tokenizer").mkdir()
    tok.save(str(tmp_path / "tokenizer/tokenizer.json"))

    class Synthetic:
        @staticmethod
        def head_weight():
            return mx.eye(5).astype(mx.bfloat16)

        def __call__(self, x, cache, return_hidden):
            assert return_hidden and not mx.any(x == 3).item()
            if cache is None:
                assert x.tolist() == [[0], [4]]
                prediction = [1, 2]
            else:
                assert x.tolist() == [[1], [2]]
                prediction = [2, 1]
            return self.head_weight()[mx.array(prediction)][:, None, :], None, 1

    records = [(np.array([prompt, 3, 3]), np.array([False, True, True]), (i, "a", "答"))
               for i, prompt in enumerate((0, 4))]
    result = generate(Synthetic(), tmp_path, records)
    assert result["empty"] == 1 and result["limit_reached"] == 0
    assert result["samples"] == 2


def test_cache_error_metrics_distinguish_roundoff_from_choice_changes():
    a = np.asarray([[50000., 50001.], [-50000., -50001.]])
    result = difference(a, a + 1.)
    assert result["mean_kl"] == 0 and result["max_abs"] == 1 and result["rmse"] == 1
    assert result["same_greedy"] == 2
    flipped = difference(a, a[:, ::-1])
    assert flipped["same_greedy"] == 0 and flipped["mean_kl"] > .1
    with pytest.raises(ValueError, match="non-finite"):
        difference(a * np.nan, a)
