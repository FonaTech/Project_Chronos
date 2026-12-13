"""Every next-token training window and every requested token must be reachable."""
import numpy as np
import pytest

from chronos.data.shards import PackedTokenStream, SFTRecords, manifest_dtype


def test_packaged_dtype_and_corrupt_sft_index_are_detected(tmp_path):
    assert manifest_dtype(tmp_path) == np.uint16
    (tmp_path / "pretrain_manifest.json").write_text('{"dtype":"uint32"}')
    assert manifest_dtype(tmp_path) == np.uint32
    np.array([80001, 80002, 80003, 80004], np.uint32).tofile(tmp_path / "x.bin")
    np.array([0, 4], np.int64).tofile(tmp_path / "x.idx")
    np.array([2], np.int32).tofile(tmp_path / "x.plen")
    ids, targets = SFTRecords(tmp_path, dtype=manifest_dtype(tmp_path)).packed_batch(3, 3)
    assert ids[0, -1] == 80004 and targets.tolist() == [[-100, -100, 80003, 80004]]
    np.array([0, 3], np.int64).tofile(tmp_path / "x.idx")
    with pytest.raises(ValueError, match="offsets"):
        SFTRecords(tmp_path, dtype=np.uint32)
    (tmp_path / "shards_manifest.json").write_text('{"dtype":"uint16"}')
    with pytest.raises(ValueError, match="conflicting"):
        manifest_dtype(tmp_path)


def test_equal_probability_per_start_including_last_and_exact_fit(tmp_path):
    np.arange(5, dtype=np.uint16).tofile(tmp_path / "a.bin")
    np.arange(10, 16, dtype=np.uint16).tofile(tmp_path / "b.bin")
    np.arange(21, 24, dtype=np.uint16).tofile(tmp_path / "c.bin")
    (tmp_path / "empty.bin").touch()
    stream = PackedTokenStream(tmp_path, seq_len=4)
    np.testing.assert_allclose(stream.weights, [1/3, 2/3, 0])
    actual = set(map(tuple, stream.batch(100)))
    assert actual == {tuple(range(5)), tuple(range(10, 15)), tuple(range(11, 16))}
    stream.seq_len = 2
    np.testing.assert_allclose(stream.weights, [3/8, 4/8, 1/8])
    assert (21, 22, 23) in set(map(tuple, stream.batch(100)))
    with pytest.raises(ValueError, match="no shard"):
        stream.batch(1, seq_len=6)


def test_full_windows_do_not_depend_on_microbatch_splits(tmp_path):
    for i, length in enumerate((3, 36, 0, 1, 4, 16, 73, 2)):
        (100 * i + np.arange(length, dtype=np.uint16)).tofile(tmp_path / f"{i}.bin")
    full, split = (PackedTokenStream(tmp_path, seq_len=4, seed=71) for _ in range(2))
    for length in (4, 15, 2, 4, 72):
        batch = full.batch(31, seq_len=length)
        micros = [split.batch(n, seq_len=length) for n in (1, 12, 11, 7)]
        np.testing.assert_array_equal(batch, np.concatenate(micros))
        np.testing.assert_array_equal(np.diff(batch, axis=1), 1)
        assert full.rng.bit_generator.state == split.rng.bit_generator.state


def test_mixed_microbatch_sizes_do_not_lose_tokens(tmp_path):
    pytest.importorskip("mlx.core")
    from chronos.mlx.training.longrun import PretrainSource, micro_budgets
    for split in ("train", "valid"):
        path = tmp_path / "pretrain" / split
        path.mkdir(parents=True)
        np.arange(128, dtype=np.uint16).tofile(path / "a.bin")
    src = PretrainSource(str(tmp_path), seq_len=16, seed=14)
    for step in (8, 16, 21, 37, 48, 65, 123):
        for micro in (8, 16, 21, 32, 67):
            plan = micro_budgets(step, micro, src.stream.seq_len)
            assert sum(plan) == step and max(plan) <= micro
            for n in plan:
                ids, labels = src.batch(n)
                assert labels.size == n
                np.testing.assert_array_equal(ids + 1, labels)
    assert micro_budgets(131072, 16384, 512) == (16384,) * 8
    assert micro_budgets(25, 10) == (10, 10, 5)
