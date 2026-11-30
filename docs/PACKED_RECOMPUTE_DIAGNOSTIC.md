# Packed-document recomputation at 10,000 updates

On a synthetic retrieval task, Chronos 0.3.6 with whole-block activation recomputation answered all 1,024 same-length held-out queries after 10,000 optimizer updates. Chronos 0.3.5 answered 160 of 1,024 with recomputation enabled and all 1,024 with recomputation disabled. Chronos 0.3.6 also answered all 1,024 in the repeated run with recomputation disabled. The comparison used shared initial weights, data, and optimizer settings.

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

## Learning curves

The runs trained on 3,072 packed rows sampled into batches of 24. They used Apple's MLX framework on the M5 Max GPU, 32-bit floating-point arithmetic, and AdamW at a learning rate of 0.002. The first training batch produced the same forward cross-entropy (3.9932) in all four configurations. Figure 2 shows how the trajectories diverged after the optimizer began updating the weights.

![Measured retrieval accuracy, matched-query accuracy, training cross-entropy, and three-pair extrapolation accuracy over 10,000 updates for four recomputation configurations](assets/packed_recompute_10000.png)

*Figure 2. Measured retrieval and training curves. **a** Answer accuracy on 1,024 unseen combinations with two key-value pairs per document (11 input tokens). **b** Fraction of 91 held-out second documents for which both query keys retrieve their assigned values. **c** Mean training cross-entropy over the updates since the preceding checkpoint, on a logarithmic scale. **d** Answer accuracy on 1,024 held-out rows with three pairs per document (15 input tokens). The dotted vertical line marks 1,000 optimizer updates. Markers indicate recorded checkpoints. The 0.3.6 off curve is the repeated control, initialized with the same weights and batch order.* [Measured checkpoints](../reports/packed_recompute_10000/measurements.json) · [Matplotlib source](../reports/packed_recompute_10000/plot.py)

With recomputation enabled, 0.3.6 scored 483 of 1,024 held-out queries (47.2%) and answered both queries correctly for 2 of 91 held-out documents at update 1,000. At update 6,000, it answered all same-length queries and both queries for every matched document. With recomputation disabled, 0.3.5 first reached full held-out accuracy at the recorded checkpoint at update 7,000. The repeated 0.3.6 control with recomputation disabled reached 100% at the recorded checkpoint at update 6,000. The 0.3.5 run with recomputation enabled reached 41.2% at update 6,000 and finished at 15.6%.

## Results at 10,000 updates

Accuracy is the fraction of top-ranked answer tokens that match their labels. Cross-entropy averages the negative log probability of the labeled answer over queries.

| Measured metric | 0.3.5, recomputation on | 0.3.6, recomputation on | 0.3.5, recomputation off | 0.3.6, recomputation off |
| --- | ---: | ---: | ---: | ---: |
| Mean training cross-entropy, last 1,000 updates | 2.0354 | 0.0000472 | 0.0001199 | 0.0000869 |
| Same-length held-out cross-entropy | 2.0400 | 0.0000861 | 0.0001144 | 0.0003050 |
| Same-length held-out accuracy | 15.6% (160/1,024) | 100% (1,024/1,024) | 100% (1,024/1,024) | 100% (1,024/1,024) |
| Both queries correct for the same held-out document | 0/91 | 91/91 | 91/91 | 91/91 |
| Three-pair extrapolation cross-entropy | 2.0809 | 3.0313 | 2.1337 | 2.5754 |
| Three-pair extrapolation accuracy | 12.4% (127/1,024) | 56.8% (582/1,024) | 64.1% (656/1,024) | 62.1% (636/1,024) |

The 0.3.5 control links the same-length retrieval failure to whole-block recomputation in the tested configuration. With recomputation disabled, both versions scored 100% on same-length retrieval in the comparison. On the three-pair split, 0.3.5 scored 64.1% and the repeated 0.3.6 control scored 62.1%. With recomputation enabled in 0.3.6, three-pair accuracy rose from 34.5% at update 1,000 to 56.8% at update 10,000, while cross-entropy rose from 1.37 to 3.03.

## Repeat of 0.3.6 with recomputation disabled

The first 0.3.6 control scored 100% at update 9,000 and 97.7% at update 10,000. We repeated that control with identical initial weights, batches, and optimizer settings. The repeat reached 100% at update 6,000 and kept that score at every recorded checkpoint through update 10,000. It answered both queries for all 91 paired documents and scored 62.1% (636/1,024) on the three-pair split.

Mean training cross-entropy over the last 1,000 updates was 0.0925 in the first control and 0.000087 in the repeat. Both runs completed all 10,000 updates. The late accuracy drop occurred in one of the two executions under the same settings. [Both execution traces](../reports/packed_recompute_10000/measurements.json)

## Scope and reproduction

The diagnostic used one initialization and synthetic inputs of 11 or 15 tokens. The runs reused the data and the first 1,000 batches from the earlier diagnostic. The 0.3.5 run with recomputation enabled scored 19.1% at update 1,000 here and 41.2% in the earlier GPU execution with the same initialization and batch order. [Recorded run metadata and predictions](../reports/packed_recompute_10000/measurements.json)

To reproduce, use an MLX environment with Apple Metal access and separate checkouts of the `v0.3.5` and `v0.3.6` tags. From this repository's root, create a fresh output directory and run the following. The first training command creates the shared initialization. [Diagnostic runner](../reports/packed_recompute_10000/diagnose.py)

```sh
run_dir=$(mktemp -d)
runner=reports/packed_recompute_10000/diagnose.py
python3 "$runner" --output "$run_dir" --make-data --steps 10000
MLX_ENABLE_TF32=0 python3 "$runner" --output "$run_dir" --source /path/to/chronos-0.3.5 --version 0.3.5 --steps 10000
MLX_ENABLE_TF32=0 python3 "$runner" --output "$run_dir" --source /path/to/chronos-0.3.6 --version 0.3.6 --steps 10000
MLX_ENABLE_TF32=0 python3 "$runner" --output "$run_dir" --source /path/to/chronos-0.3.5 --version 0.3.5 --recompute off --steps 10000
MLX_ENABLE_TF32=0 python3 "$runner" --output "$run_dir" --source /path/to/chronos-0.3.6 --version 0.3.6 --recompute off --steps 10000
repeat_dir=$(mktemp -d)
cp "$run_dir/data.npz" "$run_dir/initial.safetensors" "$repeat_dir/"
MLX_ENABLE_TF32=0 python3 "$runner" --output "$repeat_dir" --source /path/to/chronos-0.3.6 --version 0.3.6 --recompute off --steps 10000
```

To redraw Figure 2 from the published measurements, run `python3 reports/packed_recompute_10000/plot.py`.

See [Long context](LONG_CONTEXT.md) for activation recomputation settings and the recorded long-sequence memory and throughput experiments.
