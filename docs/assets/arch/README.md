# Chronos 0.3.7 architecture plates · 架构图集

[All plates with captions · 完整图注与大图](captions.md) · [Source map · 实现对照](source_map.md) · [Measurements · 实测记录](../../../reports/recurrent_training_20261213/README_zh.md)

The drawings separate hidden states, routing hints and page payloads. A repeated block denotes reuse of its physical weights. Tile counts, chip outlines and node positions are schematic. Measured quantities appear in the [experiment report](../../../reports/recurrent_training_20261213/README.md).

图中分别标出隐藏状态、路由提示和页面载荷。重复出现的物理块复用同一份权重。切片数量、芯片轮廓和节点位置均为示意。定量结果见[实验报告](../../../reports/recurrent_training_20261213/README_zh.md)。

| Plate · 图 | Preview · 预览 | Editable text · 可编辑文字 | Paths · 轮廓 | Print · 印刷 |
|---|---|---|---|---|
| Token path · 前向计算 | [PNG](chronos_forward_stack.png) | [SVG](chronos_forward_stack.svg) | [SVG](chronos_forward_stack_outlined.svg) | [PDF](chronos_forward_stack.pdf) |
| Block interior · 物理块内部 | [PNG](chronos_block_interior.png) | [SVG](chronos_block_interior.svg) | [SVG](chronos_block_interior_outlined.svg) | [PDF](chronos_block_interior.pdf) |
| Expert locality · 专家局部性 | [PNG](chronos_expert_communities.png) | [SVG](chronos_expert_communities.svg) | [SVG](chronos_expert_communities_outlined.svg) | [PDF](chronos_expert_communities.pdf) |
| Weight transfers · 权重传输 | [PNG](chronos_ssd_kernel.png) | [SVG](chronos_ssd_kernel.svg) | [SVG](chronos_ssd_kernel_outlined.svg) | [PDF](chronos_ssd_kernel.pdf) |
| Recurrent prefix · 循环前缀 | [PNG](../architecture_stack.png) | [SVG](../architecture_stack.svg) | [SVG](../architecture_stack_outlined.svg) | [PDF](../architecture_stack.pdf) |
| Page lifecycle · 专家页与缺页 | [PNG](../lazy_tiers.png) | [SVG](../lazy_tiers.svg) | [SVG](../lazy_tiers_outlined.svg) | [PDF](../lazy_tiers.pdf) |
| Forecast timing · 预测时序 | [PNG](../router_lookahead.png) | [SVG](../router_lookahead.svg) | [SVG](../router_lookahead_outlined.svg) | [PDF](../router_lookahead.pdf) |
| Latent attention · 潜在注意力 | [PNG](chronos_latent_attention.png) | [SVG](chronos_latent_attention.svg) | [SVG](chronos_latent_attention_outlined.svg) | [PDF](chronos_latent_attention.pdf) |
| Shared gradients · 共享梯度 | [PNG](chronos_shared_gradients.png) | [SVG](chronos_shared_gradients.svg) | [SVG](chronos_shared_gradients_outlined.svg) | [PDF](chronos_shared_gradients.pdf) |

## Regeneration · 复现

Run inside `docs/assets/arch`. PNG and PDF export use CairoSVG and a system Cairo library. SVG output alone requires Matplotlib and fontTools. The renderer checks text boundaries and pairwise label intersections. The PDF width is 180 mm. The PNG width at 600 dpi is 4,252 pixels.

在 `docs/assets/arch` 下运行。导出 PNG 和 PDF 需要 CairoSVG 及系统 Cairo 库。单独导出 SVG 只需 Matplotlib 和 fontTools。生成器校验文字边界及标签之间的相交。PDF 宽度为 180 毫米，600 dpi 的 PNG 宽度为 4,252 像素。

```sh
python3 -m pip install -r requirements.txt
python3 make_arch.py --outdir rendered --layout-report rendered/layout.json
python3 make_arch.py --figures kernel --formats svg --outdir vector
python3 make_arch.py --config architecture_config.json --layers layers --outdir layered
```

The configuration option adds the supplied model dimensions as a reference strip. The examples keep their illustrative topology. Omitting `--outdir` writes the repository assets. Each named plane can also be exported separately for an image editor.

指定配置后，生成器在图下附上模型维度，示例拓扑保持不变。省略 `--outdir` 会写入仓库所用的图件。还可将各个命名图层单独导出到图像编辑器。
