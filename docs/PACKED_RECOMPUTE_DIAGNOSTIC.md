# Packed-document recomputation across ten initializations

In a synthetic retrieval test, Chronos 0.3.6 with whole-block activation recomputation reached 98.53% mean held-out accuracy after 10,000 updates. Chronos 0.3.5 with recomputation enabled averaged 27.25%. The experiment used ten paired initializations and four version and recomputation configurations.

## Task and architecture

Each training row contains two independent documents separated by a boundary token. Both documents contain the queried key, with a different value for that key in each. The supervised target is the value in the second document. For example, `[K1 V3 K2 V1] [SEP] [K2 V7 K1 V5] [QUERY K1]` has target `V5`. The document mask confines attention to the query token's document.

Figure 1 shows the 110,178-parameter diagnostic model. The three physical blocks use dense feed-forward networks. The middle block runs three times with shared weights.

```mermaid
flowchart TB
    Row["Packed row: document A, separator, document B, query"]
    Row --> Emb["Token embeddings"]
    Row --> Seg["Document segment IDs"]
    subgraph Blocks["Transformer blocks"]
        direction TB
        Pre["Prelude: multi-head latent attention"] --> Loop["Shared sliding-window block: three passes"]
        Loop --> Coda["Coda: multi-head latent attention"]
    end
    Emb --> Pre
    Coda --> Head["Language-model readout"]
    Head --> Loss["Cross-entropy at the query"]
    Seg --> Mask["Same-document attention mask"]
    Mask -.-> Blocks
    Seg --> Replay["Explicit input to backward replay in 0.3.6"]
    Replay -.-> Blocks
```

*Figure 1. Recurrent model and document-mask inputs. The packed row supplies document segment IDs to attention. When whole-block recomputation is enabled, version 0.3.6 also passes those IDs to each replayed block.* [Rendered Mermaid diagram](assets/mermaid/packed_recompute_diagnostic--01.svg)

In 0.3.5, the forward pass stored the segment IDs on the attention modules and cleared them on exit. Whole-block replay could then compute attention across an earlier document boundary. In 0.3.6, the IDs are explicit arguments to the checkpointed block, so replay receives the same document boundaries as the forward pass. [0.3.5 forward cleanup](https://github.com/FonaTech/Project_Chronos/blob/v0.3.5/chronos/mlx/model.py#L200-L211) · [0.3.6 checkpointed block call](../chronos/mlx/model.py#L241-L251)

## Experimental design

Each arm trained on the same 3,072 packed rows with 24 rows per optimizer update. Runs used eager MLX 0.32.4 on the Apple M5 Max GPU, 32-bit floating-point arithmetic, and AdamW at a learning rate of 0.002. For each seed, all four arms loaded the same initial weights and used the same training batch order. The ten initializations used seeds 615 through 624. The configuration order rotated across seeds, with up to four isolated GPU processes running concurrently.

Evaluation included 1,024 unseen same-length document-and-query combinations with two pairs per document. Among them, 91 documents appeared with both of their query keys. A matched document counts as correct when the model answers both queries correctly. The extrapolation split used 1,024 rows with three pairs per document. Cross-entropy is the mean negative log probability of the labeled answer.

## Learning curves

![Held-out answer accuracy for each individual trial and the group mean under each version and recomputation configuration](assets/packed_recompute_trials_accuracy.png)

*Figure 2. Same-length retrieval under the four recomputation configurations. Thin lines show individual trials. Shading spans the pointwise 10th–90th percentiles across ten seeds and the bold line is their arithmetic mean. The vertical dotted line marks 1,000 updates. Each validation split contains 1,024 queries.*

![Individual trajectories and mean trends for training and held-out cross-entropy, matched queries, and three-pair extrapolation](assets/packed_recompute_trials_diagnostics.png)

*Figure 3. Training and generalization across ten seeds per configuration. Thin lines show individual trials and bold lines show arithmetic means. **a** Mean training cross-entropy since the previous checkpoint. **b** Cross-entropy on the same-length held-out split. **c** Fraction of 91 matched documents with both queries answered correctly. **d** Accuracy on 1,024 three-pair rows. Cross-entropy axes are logarithmic. The dotted line marks 1,000 updates.* [Measured checkpoints and statistics](../reports/packed_recompute_multiseed/measurements.json) · [Matplotlib source](../reports/packed_recompute_multiseed/plot_trials.py)

## Results at 10,000 updates

Entries show the mean and sample standard deviation across ten seeds. Accuracy standard deviations are in percentage points (pp).

| Metric | 0.3.5 on | 0.3.6 on | 0.3.5 off | 0.3.6 off |
| --- | ---: | ---: | ---: | ---: |
| Held-out accuracy, two pairs per document | 27.25% ± 6.71 pp | 98.53% ± 3.88 pp | 99.93% ± 0.10 pp | 99.20% ± 1.22 pp |
| Both queries correct on the same document | 1.65% ± 1.30 pp | 97.25% ± 8.31 pp | 99.78% ± 0.46 pp | 98.46% ± 2.55 pp |
| Three-pair extrapolation accuracy | 20.40% ± 5.06 pp | 55.54% ± 7.03 pp | 58.40% ± 6.88 pp | 55.35% ± 9.81 pp |
| Held-out cross-entropy | 1.808 ± 0.114 | 0.04995 ± 0.1234 | 0.00197 ± 0.001963 | 0.03333 ± 0.05041 |
| Three-pair cross-entropy | 2.092 ± 0.109 | 3.555 ± 1.181 | 3.365 ± 0.9349 | 3.406 ± 1.323 |
| Mean training cross-entropy, final 1,000 updates | 1.773 ± 0.1193 | 0.01143 ± 0.0261 | 0.0001455 ± 0.000103 | 0.009335 ± 0.01627 |

Paired differences subtract the two results from the same seed before averaging. Brackets give the 95% percentile interval from 20,000 bootstrap draws over the ten paired seeds.

| Paired contrast | Held-out accuracy (pp) | Matched-query accuracy (pp) | Extrapolation accuracy (pp) |
| --- | ---: | ---: | ---: |
| 0.3.6 on minus 0.3.5 on | +71.28 [+66.36, +76.13] | +95.60 [+90.22, +98.79] | +35.14 [+30.15, +39.82] |
| 0.3.5 off minus 0.3.5 on | +72.69 [+68.82, +76.70] | +98.13 [+97.25, +99.01] | +38.00 [+33.24, +42.50] |
| 0.3.6 on minus 0.3.6 off | -0.67 [-3.31, +1.10] | -1.21 [-6.59, +2.53] | +0.19 [-2.38, +2.94] |
| 0.3.6 off minus 0.3.5 off | -0.73 [-1.53, -0.12] | -1.32 [-2.97, +0.00] | -3.05 [-8.13, +1.88] |

With recomputation enabled, 0.3.6 had higher same-length accuracy than 0.3.5 at all ten paired seeds. Disabling recomputation in 0.3.5 also improved that metric in all ten pairs. In 0.3.6 the paired on–off interval spans zero. The three configurations with correct document boundaries in backpropagation averaged 55% to 58% accuracy on three-pair rows.

## Scope and reproduction

The paired results cover ten initializations with one fixed training dataset and validation split. The synthetic input lengths are 11 and 15 tokens. Document masking was enabled in all four configurations.

From this repository's root, use an MLX environment with Apple Metal access and separate checkouts of the `v0.3.5` and `v0.3.6` tags. The commands generate the shared dataset, run all four conditions per seed, and redraw the charts from the resulting measurements.

```sh
run_dir=$(mktemp -d)
runner=reports/packed_recompute_multiseed
python3 "$runner/diagnose.py" --output "$run_dir" --make-data --steps 10000
python3 "$runner/run_trials.py" --dataset "$run_dir/data.npz" --results "$run_dir" --old /path/to/chronos-0.3.5 --new /path/to/chronos-0.3.6 --workers 4
python3 "$runner/summarize_trials.py" --input "$run_dir" --output "$run_dir/measurements.json"
python3 "$runner/plot_trials.py" --input "$run_dir/measurements.json" --output "$run_dir"
```

See [Long context](LONG_CONTEXT.md) for activation recomputation settings and the recorded long-sequence memory and throughput experiments.
