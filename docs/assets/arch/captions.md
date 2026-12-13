# Architecture plates · 架构图注

## 1. Token path · 前向计算

[![Token path · 前向计算](chronos_forward_stack.png)](chronos_forward_stack.svg)

Forward paths and recurrent state. **a** Input lookup and the vocabulary head can share weights. **b** A and B identify reused blocks in layer and block order. **c** The original state enters the outer interpolation separately from the conditioned block input. IDs denote token identifiers.

前向路径与循环状态。**a** 输入查表和词表输出头可以共享权重。**b** A 与 B 分别标记逐层循环和整块循环中复用的物理块。**c** 外层插值分别接收原始状态和加过条件的物理块输出。IDs 表示词元编号。

[SVG](chronos_forward_stack.svg) · [Outlined SVG](chronos_forward_stack_outlined.svg) · [PDF](chronos_forward_stack.pdf)

## 2. Block interior · 物理块内部

[![Block interior · 物理块内部](chronos_block_interior.png)](chronos_block_interior.svg)

Two residual paths inside one block. **a** Root mean square normalization (RMSNorm) precedes each branch. **b** Multi-head latent attention (MLA) stores a compressed history. Sliding-window attention (SWA) keeps the latest keys (K) and values (V). **c** A dense gated network or a mixture of experts (MoE) supplies the feed-forward output. The router weights only the selected branch.

物理块内的两条残差路径。**a** 每个分支先执行均方根归一化（RMSNorm）。**b** 多头潜在注意力（MLA）保留压缩历史，滑动窗口注意力（SWA）保留最近的键（K）和值（V）。**c** 前馈输出可由稠密门控网络或混合专家网络（MoE）提供。路由权重只作用于被选中的分支。

[SVG](chronos_block_interior.svg) · [Outlined SVG](chronos_block_interior_outlined.svg) · [PDF](chronos_block_interior.pdf)

## 3. Expert locality · 专家局部性

[![Expert locality · 专家局部性](chronos_expert_communities.png)](chronos_expert_communities.svg)

Locality objectives and storage layout. **a** A document can concentrate dispatches within its cluster budget while other documents favor other groups. **b** The separate per-token objective ranks expert identifiers (IDs) using current dispatches and optional history. **c** Coactivation traces can define a different offline packing. Node positions and counts are schematic.

局部性目标与存储布局。**a** 每个文档可以将派发集中在预算允许的聚落内，不同文档可偏好不同聚落。**b** 独立的词元级目标利用当前派发和可选历史为专家编号（ID）排序。**c** 离线打包可从共激活轨迹构建另一种分区。图中节点位置和数量均为示意。

[SVG](chronos_expert_communities.svg) · [Outlined SVG](chronos_expert_communities_outlined.svg) · [PDF](chronos_expert_communities.pdf)

## 4. Weight transfers · 权重传输

[![Weight transfers · 权重传输](chronos_ssd_kernel.png)](chronos_ssd_kernel.svg)

Expert weight and optimizer transfers. **a** Apple MLX evaluates selected arrays in unified memory. **b** PyTorch can coordinate host-to-device (H2D) transfers with CUDA events. **c** The paged MLX optimizer reads and writes expert master weights and moments in 32-bit floating point (FP32). SSD denotes a solid-state drive. ID denotes an identifier.

专家权重与优化器状态的传输。**a** Apple MLX 在统一内存中求值所选数组。**b** PyTorch 可用 CUDA 事件协调主机到设备（H2D）的传输。**c** MLX 分页优化器以 32 位浮点（FP32）读写专家主权重和动量。SSD 表示固态硬盘，ID 表示编号。

[SVG](chronos_ssd_kernel.svg) · [Outlined SVG](chronos_ssd_kernel_outlined.svg) · [PDF](chronos_ssd_kernel.pdf)

## 5. Recurrent prefix · 循环前缀

[![Recurrent prefix · 循环前缀](../architecture_stack.png)](../architecture_stack.svg)

A two-group recurrent prefix. **a** Later passes revisit a local and a global layer before adaptive computation time (ACT) mixing. **b** Sliding-window attention (SWA) retains a bounded tail. Multi-head latent attention (MLA) stores a compressed history. A new query (Q) reads keys (K) and values (V). **c** The mixture of experts (MoE) requests weights from a solid-state drive (SSD) into dynamic random-access memory (DRAM).

两组循环前缀。**a** 后续轮次在自适应计算时间机制（ACT）混合前重访一层局部注意力与一层全局注意力。**b** 滑动窗口注意力（SWA）保留有限的尾部，多头潜在注意力（MLA）保留压缩历史。新查询（Q）读取键（K）和值（V）。**c** 混合专家网络（MoE）从固态硬盘（SSD）向动态随机存取内存（DRAM）请求权重。

[SVG](../architecture_stack.svg) · [Outlined SVG](../architecture_stack_outlined.svg) · [PDF](../architecture_stack.pdf)

## 6. Page lifecycle · 专家页与缺页

[![Page lifecycle · 专家页与缺页](../lazy_tiers.png)](../lazy_tiers.svg)

Page layout and cold misses. **a** One expert identifier (ID) can index slices across physical layers. **b** Apple MLX lets a demand request join a pending prefetch. **c** The synchronous PyTorch policy waits for weights. Its asynchronous policy can queue the request and use shared fallback for the current token.

页面布局与冷缺页。**a** 一个专家编号（ID）可以索引各物理层的切片。**b** Apple MLX 允许按需请求等待已开始的同页预取。**c** PyTorch 的同步策略等待权重就绪。异步策略可以将请求排队并在当前词元使用共享专家兜底。

[SVG](../lazy_tiers.svg) · [Outlined SVG](../lazy_tiers_outlined.svg) · [PDF](../lazy_tiers.pdf)

## 7. Forecast timing · 预测时序

[![Forecast timing · 预测时序](../router_lookahead.png)](../router_lookahead.svg)

Dispatch and the causal forecast. **a** A gate supplies weights to a mixture of experts (MoE). The shared mean receives the hidden state independently. **b** Before the next forward pass, Apple MLX can use the sampled identifier (ID), a prior forecast and access history to request pages.

专家派发与因果预测。**a** 门控为混合专家网络（MoE）的所选专家提供权重。共享均值分支单独接收隐藏状态。**b** 下一次前向计算之前，Apple MLX 可以使用已采样的词元编号（ID）、先前的预测和访问历史请求页面。

[SVG](../router_lookahead.svg) · [Outlined SVG](../router_lookahead_outlined.svg) · [PDF](../router_lookahead.pdf)

## 8. Latent attention · 潜在注意力

[![Latent attention · 潜在注意力](chronos_latent_attention.png)](chronos_latent_attention.svg)

Multi-head latent attention (MLA) in its expanded form. **a** The query (Q) comes directly from the input. Keys (K) and values (V) share one compressed latent. Root mean square normalization (RMSNorm) precedes rotary position embedding (RoPE) on the rotary query path. **b** Only the writer appends to history. Caching rotated keys is optional. **c** Readers use fresh queries against the writer’s view. The view lasts for one forward pass.

多头潜在注意力（MLA）的展开路径。**a** 输入直接投影得到查询（Q）。键（K）和值（V）共用一份压缩潜变量。查询的旋转分支先做均方根归一化（RMSNorm），再施加旋转位置编码（RoPE）。**b** 只有写入轮次会追加历史。旋转键可以选择性缓存。**c** 各读取轮次用新查询访问写入轮次提供的视图。该视图只在本次前向内有效。

[SVG](chronos_latent_attention.svg) · [Outlined SVG](chronos_latent_attention_outlined.svg) · [PDF](chronos_latent_attention.pdf)

## 9. Shared gradients · 共享梯度

[![Shared gradients · 共享梯度](chronos_shared_gradients.png)](chronos_shared_gradients.svg)

Recurrent training and adaptive state mixing. **a** Each call casts shared keys and values (KV) to compute precision for its query (Q). Gradients meet in 32-bit floating point (FP32). **b** Repeated token identifiers (IDs) contribute to one embedding row. **c** In this example the second state gets weight *w*. The threshold-crossing state gets the remainder. The final call executes with zero mixture weight.

循环训练与自适应状态混合。**a** 各轮用新查询（Q）读取共享的键和值（KV），并将后者转换为计算精度。反向梯度以 32 位浮点数（FP32）累加。**b** 多个相同的词元编号（ID）向同一嵌入行贡献梯度。**c** 本例中第二个状态获得权重 *w*，越过阈值的状态获得剩余权重。最后一次调用仍执行，混合权重为零。

[SVG](chronos_shared_gradients.svg) · [Outlined SVG](chronos_shared_gradients_outlined.svg) · [PDF](chronos_shared_gradients.pdf)
