# Recurrent depth, expert pages and memory in Chronos 0.3.7

[中文](README_zh.md) · [Recorded results](measurements.json) · [Values behind the figures](figures/panel_data.json) · [Reproduction](../../experiments/recurrent_training/README.md)

**The four-pass model predicted development tokens more accurately than its independently trained one-pass control.** At 14,980,333 parameters, four passes reduced development perplexity from 394.21 to 361.91. Both runs started from identical weights and saw the same training tokens. The 8.20% reduction required 18 physical block calls per forward pass, compared with six for the control. [Paired results, `a_d1` and `a_new`](measurements.json)

These short runs used one seed (1234) on an Apple M5 Max with MLX 0.32.4. Recipe selection used the same development data as the comparisons. The runs establish neither a generalization gain across seeds nor a performance advantage at equal elapsed time.

## 1. What changes on each pass

Figure 1 shows the two-group variant. The first pass visits every physical layer. Later passes revisit the first local and global attention layers of the recurrent block. Each reader computes a new query against the first pass's keys and values. The router can reuse expert identifiers while recomputing their scores. [Forward loop](../../chronos/mlx/model.py) · [Expert dispatch](../../chronos/mlx/moe.py)

![A full first pass, a shorter feedback path and separate attention and expert stores](../../docs/assets/architecture_stack.png)

*Figure 1. Recurrent computation and expert residency. **a** The copper path repeats the prefix before adaptive computation time (ACT) combines depth states. **b** Sliding-window attention (SWA) retains a bounded tail. Multi-head latent attention (MLA) reconstructs keys (K) and values (V) from latent history for fresh queries (Q). **c** The mixture of experts (MoE) can request a missing page from a solid-state drive (SSD) into dynamic random-access memory (DRAM). [Editable vector](../../docs/assets/architecture_stack.svg)*

The block receives the current state plus the embeddings for the repeat and the group. The controller interpolates from the unconditioned state to the block output. A unit step returns the block output directly, without any guarantee of convergence. [Controller implementation](../../chronos/model/recurrent.py)

```math
\begin{aligned}
z &= h + e_r + u_g,\\
h' &= h + \alpha_g\left[F_g(z)-h\right].
\end{aligned}
```

The input embedding scale changes the lookup path alone. The tied output projection keeps its own scale. The embedding learning-rate multiplier acts on the optimizer update. Shared routing, a detached predictor input and page supervision also changed in the combined recipe. [Configuration and defaults](../../chronos/model/config.py) · [Optimizer](../../chronos/mlx/training/optim.py)

## 2. Prediction quality at fixed token counts

The 15M comparison used 400 updates of 8,192 tokens. The 30M comparison used 72 updates of 131,072 tokens and 29,683,397 parameters. Within each size, every update matched by hash over ordered input and target pairs. Figure 2 separates independently trained controls from truncating an existing checkpoint. [Training records, `small` and `medium`](measurements.json)

![Learning curves, six independently trained controls and a depth sweep with fixed checkpoints](figures/quality.png)

*Figure 2. Measured development loss and perplexity. **a** Each 15M curve covers 3,276,800 training tokens. The update axis uses a base-two logarithmic scale. **b** The models share a parameter count. The one-pass run leaves the controller inactive. **c** Each 30M curve holds its weights fixed at 9,437,184 training tokens. LR denotes peak learning rate. M denotes millions. Lower values are better. [Data](figures/panel_data.json)*

Changing only the code left 15M perplexity close to the original value, 811.97 versus 811.25. Raising the original peak learning rate from 0.0015 to 0.005 yielded 591.06. The combined full-loop recipe at 0.003 reached 361.91. Its 55.39% reduction against the original includes all recipe changes. [Controls, `a_base`, `c_default`, `a_oldft`, `a_new`](measurements.json)

Against the independent one-pass control, the full loop reduced cross-entropy by 0.08550 nats per token. A paired 95% interval for the reduction was 0.07969–0.09113. The calculation resampled windows within each source 10,000 times. It measures window variation conditional on these two checkpoints. [Paired comparison](measurements.json) · [Resampling](../../experiments/recurrent_training/compare.py)

The two-group variant repeats the first local and global pair in block order with a fixed unit step. It reached 348.36 at 15M and 407.55 at 30M. At 30M the depth limit of eight allows 20 calls across six physical layers. That run also changed the step size and peak learning rate relative to the original. [Runs `f_g2` and `p30_g2`](measurements.json)

The 30M runs used 65 updates at length 512, four at 2,048 and three at 4,096. Retuning the original model alone left much of the gap to the combined recipe. [30M comparisons](measurements.json)

| Measured 30M model | Peak learning rate | Development perplexity | Maximum block calls |
|---|---:|---:|---:|
| Original | 0.0015 | 1,451.55 | 34 |
| Original with higher learning rate | 0.003 | 1,331.35 | 34 |
| Full loop at original rate | 0.0015 | 542.74 | 34 |
| Full loop at higher rate | 0.0025 | 532.72 | 34 |
| One group with unit step | 0.0025 | 426.23 | 13 |
| Two groups with unit step | 0.0025 | 407.55 | 20 |

**Longer history still has an observed failure case.** A separate one-group 30M checkpoint scored the same 128-token continuations in 18 document spans. Extending history from 512 to 2,048 tokens increased mean loss from 5.87886 to 5.93746. The sample contains 2,304 targets. [Paired continuation test, `long_dev`](measurements.json)

## 3. Page hits and disk reads

A first-use hit means the page was ready on the first request for an expert identifier within a decode step. Recurrent revisits count only in the all-selection rate. Figure 3 links both rates to disk reads attributed to the worker by macOS. [Counters](../../chronos/mlx/expert_store.py) · [Measurement procedure](../../experiments/recurrent_training/measure.py)

![First-use and all-selection hits, process disk reads and a sweep of resident expert capacity](figures/pages.png)

*Figure 3. Measured page traffic for fixed decode inputs. **a** The 15M runs keep six of 24 expert identifiers (IDs) resident. **b** Process reads exclude prefill. **c** The same 30M checkpoint runs at five capacities on a logarithmic vertical scale. Each run covers ten prompts and 240 decode steps. MiB denotes mebibytes. M denotes millions. [Data](figures/panel_data.json)*

All three 15M checkpoints used the same forecast policy at inference. Off disables the page term during training. Base raises its weight from zero to 0.03 while keeping the history coefficient at 0.75. Strong changes both weights to 0.08 and 1.25 respectively. [Settings and measurements, `a_noeco`, `a_new`, `a_hi`](measurements.json)

| Measured quantity | Off | Base | Strong |
|---|---:|---:|---:|
| First-use hits / requests | 976 / 1,438 | 916 / 1,061 | 847 / 906 |
| Page materializations | 568 | 201 | 78 |
| Process disk reads (bytes) | 421,101,568 | 149,016,576 | 57,827,328 |
| Development perplexity | 361.37 | 361.91 | 365.27 |

Base reduced process reads by 64.61% against Off. The all-selection hit rate at Base was 98.21%, versus 86.33% on first use. Routing became more concentrated. The largest within-layer share of one identifier rose from 7.00% in the original 15M model to 20.84% in Base. All 24 identifiers still appeared. [Routing counts](measurements.json)

With the Base weights fixed, the earlier planner recorded 860 first-use hits in 1,061 requests. Forecasting without the sampled-token head recorded 879. Adding that head raised the count to 916. The planner sees the sampled token, the previous prediction and access history before the forward pass. [Planner controls, `a_new_planned`, `a_new_prior`, `a_new`](measurements.json)

The 30M checkpoint read 3,450.73 MiB at four pages and 277.23 MiB at eight pages. Resident expert payload rose from 9 to 18 MiB. A page contains the weights for one identifier across physical layers. These payloads exclude the backbone, attention state, allocator and file cache. [Capacity sweep, `paging`](measurements.json)

The test used private page files with `F_NOCACHE` on macOS. Process read counters cannot measure flash-cell traffic. All ten configurations matched fully resident logits at 250 positions each. Each configuration also reproduced a separate 120-token greedy stream across the prompts. The comparison used exact materialization. Shared fallback can change outputs. [Reader](../../experiments/recurrent_training/footprint.py) · [Checks](measurements.json)

## 4. Persistent attention state and training memory

The 30M checkpoint allocated six key–value (KV) slots. At 4,096 tokens, their 16-bit brain floating-point (BF16) tensors occupied 4.50 MiB. A separate slot for every maximum-depth call would require an estimated 15.00 MiB under the same layer shapes. Figure 4 separates this accounting from training memory. [Cache inventory, `kv`](measurements.json)

![Persistent cache payload by length and active training allocations under recomputation or optimizer paging](figures/memory.png)

*Figure 4. Decode storage and active training allocations. **a** The dashed line estimates a key–value (KV) slot per call. Filled marks measure brain floating-point (BF16) and 8-bit integer (INT8) caches. **b** Apple MLX training peaks compare recomputation in the first two pairs and optimizer paging in the last. MiB denotes mebibytes. M denotes millions. [Data](figures/panel_data.json)*

Incremental decoding and full-prefix scoring agreed on 238 of 240 BF16 top choices. Both changes occurred at length 512. The largest absolute logit difference was 1.75801. The INT8 cache matched all 240 choices against the BF16 full-prefix reference, with nonzero logit differences. Full 32-bit floating point (FP32) matched all 160 choices in its separate sweep. These checks compare execution paths. They do not rank cache precision. [Errors by length](measurements.json)

Recomputation reduced the full-loop MLX peak from 3,411 to 2,190 MiB. With one later group, it reduced the peak from 2,398 to 1,767 MiB. Both pairs used 8,192 tokens per microbatch. The final weight files matched byte for byte within each pair. The MLX counter excludes some process memory. [Training peaks, `memory`](measurements.json)

With recomputation and 2,048-token microbatches, optimizer paging reduced the peak from 1,011 to 910 MiB. macOS attributed 1,705,811,968 bytes of writes to the paged worker over 16 updates. The final weights matched. MLX pages the routed experts' FP32 master weights and moments. Compute weights and gradients remain resident. [Optimizer implementation](../../chronos/mlx/training/paged_optim.py) · [Write counts](measurements.json)

A separate resume test matched all 526 model tensors after five MLX updates. The PyTorch Metal test matched 90 compute and 90 master tensors after resume. These checks cover the tested configurations. [Resume checks](measurements.json) · [Test driver](../../experiments/recurrent_training/verify_paging.py)

## 5. Numerical checks and limits

Repeated low-precision additions can erase contributions before the optimizer receives them. The release accumulates embedding scatter and shared attention contributions in FP32. Figure 5 shows the temporary shared view used during training. The persistent generation cache retains its configured storage precision. [MLX attention](../../chronos/mlx/attention.py) · [PyTorch attention](../../chronos/model/hybrid_attention.py)

![Shared projection gradients, repeated embedding indices and a depth mixture](../../docs/assets/arch/chronos_shared_gradients.png)

**Figure 5.** Recurrent training and adaptive state mixing. **a** Each call casts shared keys and values (KV) to compute precision for its query (Q). Gradients meet in 32-bit floating point (FP32). **b** Repeated token identifiers (IDs) contribute to one embedding row. **c** In this example the second state gets weight *w*. The threshold-crossing state gets the remainder. The final call executes with zero mixture weight. [Vector](../../docs/assets/arch/chronos_shared_gradients.svg)

| Measured synthetic case | 0.3.6 | 0.3.7 | Reference |
|---|---:|---:|---:|
| One embedding row used 8,192 times, unit gradient | 256 | 8,192 | 8,192 |
| Shared value gradient after cancellation | 0 | 0.005859375 | 6 × 2⁻¹⁰ |
| Cross-entropy for seven equal logits at 2²⁵ | 0 | 1.94591010 | ln 7 |
| Readout gradient relative error against a once-rounded reference | 0.004543 | 0.000072 | 0 |

The cancellation test sums one positive unit, six small contributions and one negative unit. Both attention types recovered the expected value across 1,024 entries on PyTorch CPU and MLX Metal. The readout test used 8,192 rows, 32,768 classes and chunks of 1,024 rows. [Recorded probes, `numerics`](measurements.json) · [Reference calculations](../../experiments/recurrent_training/numerics.py)

**Scope.** The quality runs used development snapshots during implementation. The original model came from [v0.3.6](https://github.com/FonaTech/Project_Chronos/tree/v0.3.6). The groups `a`, `c`, `f`, `b30` and `p30` retain their distinct source fingerprints. The later numerical and page probes used the release candidate. The small and medium sets contain 81,920 and 61,440 development targets across five sources. The main development estimates include unfiltered windows. The separate long-history test excluded flagged overlaps. Independent confirmation, equal-time ranking and downstream task quality remain open. [Conditions and hashes](measurements.json)
