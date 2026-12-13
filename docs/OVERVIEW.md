# Chronos: a map of computation, routing and residency

Chronos is a decoder-only transformer with recurrent-depth execution and optional sparse expert MLPs. A separate runtime manages out-of-core expert weights. The model graph, learned routing and storage policy have distinct contracts.

![Chronos configurable forward stack](assets/architecture_stack.png)

*Figure O1. A two-group recurrent prefix. **a** Later passes revisit a local and a global layer before adaptive computation time (ACT) mixing. **b** Sliding-window attention (SWA) retains a bounded tail. Multi-head latent attention (MLA) stores a compressed history. A new query (Q) reads keys (K) and values (V). **c** The mixture of experts (MoE) requests weights from a solid-state drive (SSD) into dynamic random-access memory (DRAM).*

## 1. Computation: reuse parameters, track state

The backbone contains prelude blocks, recurrent physical groups and coda blocks. Repeated execution shares each physical block's parameters while evolving hidden states.

The actual group update conditions the input on iteration and group embeddings:

$$
\begin{gathered}
h^{\ast}=h+e_r+u_g,\\
h'=h+\alpha_g\bigl[F_{P+g}(h^{\ast};𝒦)-h\bigr].
\end{gathered}
$$

The full block $F$ includes attention and an MLP with two internal residual additions. The outer interpolation is a separate controller operation. A small step size can damp an update; it does not by itself prove contraction or convergence.

```mermaid
flowchart LR
  EMB["Input lookup"] --> PRE["Prelude once"] --> CORE["Physical groups reused"] --> CODA["Coda once"] --> HEAD["Final norm and output head"]
  CORE -. "block order or layer order" .-> CORE
  COND["Iteration / group conditioning"] -.-> CORE
  KV["Attention cache policy"] -.-> CORE
```

Class defaults, planner recommendations and saved checkpoint fields are separate authorities. In the inspected class, omitted loop-order and step-parameterization keys resolve to layer order and clamp. A planner can recommend other settings. [KERNEL_ARCHITECTURE.md](KERNEL_ARCHITECTURE.md) gives the complete graph; [LOOP_DEPTH.md](LOOP_DEPTH.md) separates resource-matched measurements.

## 2. Routing: sparse computation and a shared mean

With `use_moe=True`, every physical block uses a routed-plus-shared MLP. Attention still alternates MLA and SWA by physical parity when hybrid attention is enabled. It is not the MoE family that appears only in every other block.

For selected experts $I(h)$, the normal available-expert output is

$$
M(h)=\sum_{i\in I(h)}a_iE_i(h)+\frac1{S_s}\sum_{j=1}^{S_s}S_j(h),
$$

when shared experts exist. A router scores experts; it does not supply the experts' hidden-state inputs. An optional shared-ID routing scope can reuse selected IDs across recurrent calls while re-evaluating their scores.

![Dispatch and future expert prediction](assets/router_lookahead.png)

*Figure O2. Dispatch and the causal forecast. **a** A gate supplies weights to a mixture of experts (MoE). The shared mean receives the hidden state independently. **b** Before the next forward pass, Apple MLX can use the sampled identifier (ID), a prior forecast and access history to request pages.*

The default locality objective penalizes mass outside a per-stream cluster budget and rewards a balanced marginal. The alternative mutual-information objective also rewards concentration within each stream. Offline graph clustering uses coactivation traces to pack storage files.

```mermaid
flowchart LR
  ROUTE["Current router"] --> COMPUTE["Sparse expert computation"]
  PART["Fixed expert partition"] --> LOSS["Optional locality objective"] --> ROUTE
  LOOK["Future-token expert predictor"] --> REQUEST["Prefetch requests"]
  TRACE["Offline coactivation graph"] --> LAYOUT["Optional repacked layout"]
  REQUEST --> STORE["Expert store"]
  LAYOUT --> STORE
  COMPUTE --> NEXT["Next hidden state"]
```

[MOE_ROUTING.md](MOE_ROUTING.md), [CLUSTER_LOCALITY.md](CLUSTER_LOCALITY.md) and [LOOKAHEAD.md](LOOKAHEAD.md) derive these mechanisms and describe their gradient paths.

## 3. Residency: separate exact loading from fallback

Expert weight files, loaded arrays and materialized expert modules occupy different residency states. Torch/CUDA can use host caching and device promotion. MLX uses unified memory and has a different materialization path.

A cold `on_demand` miss queues the exact requested expert and uses shared fallback for the current dispatch. `sync_on_demand` waits for the selected expert. Their quality and equivalence claims therefore differ.

```mermaid
stateDiagram-v2
  [*] --> Cold
  Cold --> Queued: prediction or actual demand
  Queued --> Warm: load and evaluate
  Warm --> Resident: materialize or bind
  Resident --> Running: selected dispatch
  Running --> Resident
  Resident --> Warm: eviction from hot tier
  Cold --> Fallback: approximate cold-miss policy
  Fallback --> Queued
```

A bounded resident cache does not prove a bounded transient load peak. A cluster-load counter does not determine physical SSD traffic. [LAZY_EXPERTS.md](LAZY_EXPERTS.md) gives state transitions; [RESIDENCY.md](RESIDENCY.md) gives counter definitions and policy evidence.

## 4. Theory, evidence and correctness

The theory chapters explain sufficient conditions and resource scaling. The measurement chapters report particular checkpoints and workloads. The distinction is central to interpreting results.

| Question | Chapter |
|---|---|
| What executes, and which tensors cross each boundary? | [Kernel architecture](KERNEL_ARCHITECTURE.md) |
| What do the symbols and axes mean? | [Symbols and units](SYMBOLS.md) |
| Which stability and information arguments can be derived? | [Theory](THEORY.md) |
| How are compressed/global and local attention implemented? | [Attention](ATTENTION.md) |
| When can draft/verify preserve the target distribution? | [Self-speculative decoding](SPEC_DECODE.md) |
| Which long-context paths save temporary memory? | [Long-context execution](LONG_CONTEXT.md) |
| What do existing records establish, and what remains unmeasured? | [Reproducibility](REPRODUCIBILITY.md) |

The inspected implementation supports these mechanisms. Their utility for a new model size, corpus or machine needs matched measurement. No benchmark number is transferred from a synthetic locality task to a real checkpoint without the corresponding experiment.
