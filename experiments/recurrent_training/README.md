# Reproducing the recurrent training study

[English report](../../reports/recurrent_training_20261213/README.md) · [中文报告](../../reports/recurrent_training_20261213/README_zh.md) · [Machine-readable conditions](../../reports/recurrent_training_20261213/measurements.json)

Run from the repository root in a source checkout. The published results are single-seed development measurements. The data, checkpoints, generated optimizer pages and absolute paths stay outside this repository.

## Reading the records

| Record | What was held fixed | What changed |
|---|---|---|
| `small.a_base`, `a_oldft` | Original 0.3.6 implementation and 15M shape | Peak learning rate |
| `small.c_default` | Original settings | Intermediate kernel fixes only |
| `small.a_d1`, `a_new` | Same implementation, initialization, stream and peak learning rate | Independently trained one-pass and four-pass models |
| `small.f_d1`, `f_full`, `f_g1`, `f_g2` | Later development snapshot | Disabled recurrence, full recurrence or a repeated prefix |
| `medium.b30_default`, `b30_same`, `p30_g2` | 30M shape, curriculum, ordered token pairs | Original, combined recipe at the original learning rate, or two-group variant |
| `memory` | Identical stream and final model weights within each pair | Activation recomputation or optimizer paging |
| `paging` | Same prompts and next-token inputs | Training objective, planner or number of resident pages |
| `kv` | Pair checkpoint, prefix content at each length | Incremental cache precision and whole-prefix reference |

Under each size, `arms` stores the runs and `controls` stores the common settings. The 16-character source fingerprint identifies a kernel snapshot. The full training script and per-update input digests are separate fields. The original and two-group arms differ in controller step initialization. Compare `initial_excluding_dt_sha256` for those pairs. The original and full-loop 15M runs also match the complete initial hash.

The scripts below rerun the protocol on the checkout you supply. Several development snapshots predate the final kernel. The reports preserve those measurements. A new run on the release can yield different weights.

## Redraw or inspect without a GPU

The figures need only NumPy, Matplotlib and [the measurements](../../reports/recurrent_training_20261213/measurements.json). The plotting script checks the rendered label bounds and writes a lookup table of source fields. In the table, `page` is a JSON pointer into the unpaginated record.

```sh
report=reports/recurrent_training_20261213
python3 "$report/plot.py" --out runs/redrawn --pdf --svg
python3 "$report/check.py"
```

## Controlled training

Training requires Apple silicon and the project's MLX dependencies. The data directory should contain `tokenizer/tokenizer.json`, `shards/shards_manifest.json` and packed pretraining files in `shards/pretrain/{train,valid}`. Use your own authorized data. All output directories below must be fresh.

```sh
export MLX_ENABLE_TF32=0
export DATA=/path/to/your/data
exp=experiments/recurrent_training
report=reports/recurrent_training_20261213
mkdir -p runs/recurrent/base
git archive v0.3.6 | tar -x -C runs/recurrent/base

# Numerical reference cases need no corpus.
python3 "$exp/numerics.py" --reference runs/recurrent/base --candidate . \
  --out runs/recurrent/numerics.json

# These arguments select the 15M full-loop development recipe.
recipe=$(python3 -c 'import json,sys
r=json.load(open(sys.argv[1]))
print(json.dumps(r["small"]["arms"]["a_new"]["overrides"]))' "$report/measurements.json")

python3 "$exp/train.py" --source runs/recurrent/base --data "$DATA" \
  --out runs/recurrent/original --matched-data --sweep --lr 0.0015
python3 "$exp/train.py" --source . --data "$DATA" \
  --out runs/recurrent/combined --matched-data --sweep --lr 0.003 --override "$recipe"
python3 "$exp/score.py" --source runs/recurrent/base --data "$DATA" \
  --run runs/recurrent/original --out runs/recurrent/original/score.json --sweep
python3 "$exp/score.py" --source . --data "$DATA" \
  --run runs/recurrent/combined --out runs/recurrent/combined/score.json --sweep
python3 "$exp/compare.py" --pair runs/recurrent/original runs/recurrent/combined \
  --out runs/recurrent/paired.json
```

For a one-pass control, add `"recurrent_enabled": false` to the combined overrides and keep the same learning rate. A depth override during evaluation measures a different effect.

For the medium protocol, use `--config experiments/recurrent_training/baseline_30m.json --curriculum --seq 512 --steps 72 --tokens 131072 --micro 16384 --warmup 0.02 --eval-rows 24`. Select each arm's `peak_lr` and `overrides` from `medium.arms`. Compare the unit-step variant with `--allow-dt` only when the other initial tensors match.

## Memory, storage and output checks

```sh
python3 "$exp/verify_paging.py" --data "$DATA" --torch-device mps \
  --out runs/recurrent/optimizer.json
python3 "$exp/measure.py" --data "$DATA" --source . \
  --checkpoint runs/recurrent/combined/chronos_pretrain.pth \
  --residency forecast --paging expert --uncached-pages --pages 6 \
  --rows 2 --prefix 48 --decode 24 --greedy-tokens 12 --out runs/recurrent/pages.json
```

The page reader creates temporary per-expert files on macOS. It requests uncached reads and records process counters. Removing `--uncached-pages` tests an ordinary filesystem path. Warm operating-system caches can produce zero disk reads despite application-level misses. Timing on a shared GPU cannot support a speed claim.

For a checkpoint supporting 4,096 positions, run the cache test against whole-prefix logits. It checks the actual cache slots and tensor sizes against the estimator.

```sh
python3 "$exp/kv_audit.py" --checkpoint "$CHECKPOINT" --data "$DATA" \
  --lengths 256 512 1024 1025 2048 4096 --steps 8 --out runs/recurrent/kv.json
```

## Separation of development and confirmation

The main results use `--split dev` without overlap filtering. A confirmation run requires an audit and uses the second validation region. `audit_data.py` checks the input digests and flags exact overlaps. `run_suite.py` accepts a fixed plan, records its checksums and refuses to replace incomplete results. The scripts for transfer scoring and alternative context schedules are utilities. The release makes no claim from uncompleted runs.

```sh
python3 "$exp/audit_data.py" --data "$DATA" --seq 256 512 --overlap-span 64 \
  --out runs/recurrent/audit.json
python3 "$exp/run_suite.py" --help
```

The archival collector `reports/recurrent_training_20261213/collect.py` expects the original run identifiers and unmodified log directory. The checked-in measurements suffice for rendering and for verifying each plotted value.
