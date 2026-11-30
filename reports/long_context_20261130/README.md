# Long-context kernel measurements for 0.3.6

The records cover the packed-document gradient fix and execution of a 49,775,813-parameter checkpoint on an Apple M5 Max. The GPU measurements used MLX 0.32.4 and PyTorch 2.10.0. The model used four recurrent groups, three iterations, and a mixture of global MLA and sliding-window attention.

| Record | Measurement |
| --- | --- |
| [Before](recompute_before.json) and [after](recompute_after.json) | MLX CPU, FP32, with and without activation recomputation on packed rows. For each parameter, the numerator is the largest absolute gradient difference. The denominator is the largest absolute reference gradient, floored at 1e-12. Each record reports the largest ratio across parameters. |
| [MLX GPU](metal.json) | Full-model BF16 synthetic forward and backward at three lengths. The file also lists individual times for a single recurrent MLA layer. Projection reuse alternates with separate projections. Each mode has one warm-up and seven timed observations. |
| [PyTorch MPS](mps.json) | Full-model BF16 synthetic forward and backward at the same shapes. Each backend drew its own synthetic inputs. The measurements exclude optimizer updates. |
| [BF16 device comparison](bf16_parity.json) | Both GPU backends scored the same target positions from one held-out record. The trunk used BF16 and the output projection used FP32. |

## Reproduction

From the repository root, the gradient fixture runs on seeded synthetic data. For a 0.3.5 baseline, invoke the 0.3.6 copy of the script with the 0.3.5 checkout as the working directory and on the import path.

```sh
PYTHONPATH=. python reports/long_context_20261130/check_recompute.py
MLX_ENABLE_TF32=0 python -m pytest -q tests/test_packed_training_parity.py
```

The GPU scripts accept a run-spec JSON, a PyTorch state dictionary and an output JSON path. The two benchmarks need the model configuration and matching weights. The device comparison also reads the run spec's tokenizer and serialized English–Chinese validation shards. Replaying the recorded device comparison requires the original checkpoint and record.

```sh
PYTHONPATH=. python reports/long_context_20261130/bench_metal.py "$SPEC" "$WEIGHTS" /tmp/chronos-mlx.json
PYTHONPATH=. python reports/long_context_20261130/bench_mps.py "$SPEC" "$WEIGHTS" /tmp/chronos-mps.json
MLX_ENABLE_TF32=0 PYTHONPATH=. python reports/long_context_20261130/compare_devices.py "$SPEC" "$WEIGHTS" /tmp/chronos-parity.json
```
