"""Static parameter and memory budgets matching the Chronos physical graph."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Dict, Optional


DTYPE_BYTES = {
    "fp32": 4, "float32": 4,
    "bf16": 2, "bfloat16": 2,
    "fp16": 2, "float16": 2,
    "int8": 1,
    "nf4": 0.5,
}


def _base_intermediate(hidden_size: int) -> int:
    """ChronosBaseConfig auto-derivation: ceil(h·π/64)·64."""
    return int(math.ceil(hidden_size * math.pi / 64) * 64)


@dataclass
class ArchConfig:
    hidden_size: int = 256
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    vocab_size: int = 6400
    # intermediate_size / moe_intermediate_size: when None, auto-derive from
    # hidden_size via the ChronosBaseConfig rule so the estimate matches the trainer.
    intermediate_size: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    head_dim: Optional[int] = None
    use_moe: bool = True
    layer_aware_lookahead: bool = False
    recurrent_latent_refinement: bool = True
    max_inference_depth: Optional[int] = None
    image_patch_size: int = 16
    num_experts: int = 4
    num_experts_per_tok: int = 1
    num_shared_experts: int = 1
    max_position_embeddings: int = 2048
    lookahead_steps: int = 2
    kv_latent_dim: int = 64
    rope_dim: Optional[int] = None
    sliding_window_size: int = 2048
    use_hybrid_attention: bool = True
    tie_word_embeddings: bool = True
    dtype: str = "fp16"
    recurrent_enabled: bool = True
    # None → derived like the model (layers − prelude − coda); a fixed default
    # here silently moved layers from the recurrent groups into the coda.
    recurrent_groups: Optional[int] = None
    architecture_version: int = 2
    recurrent_attention_mode: Optional[str] = None
    recurrent_depth: int = 1
    recurrent_later_topk: int = 0
    recurrent_later_groups: int = 0
    router_scope: str = "per_iteration"
    kv_cache_dtype: str = "auto"
    kv_quant_group_size: int = 32
    mla_cache_rope: bool = False
    prelude_layers: int = 0
    coda_layers: int = 0
    min_recurrent_depth: int = 1
    training_paging: bool = False
    optimizer_paging: bool = False
    resident_experts: Optional[int] = None
    max_resident_experts: Optional[int] = None
    ram_budget_mb: Optional[float] = None
    page_size_mb: int = 64
    ram_load_ratio: float = 1.0
    offload_working_set_experts: Optional[int] = None
    observed_active_experts: Optional[int] = None
    recommended_working_set_experts: Optional[int] = None
    modalities: tuple[str, ...] = ()
    image_size: int = 224
    max_image_tokens: int = 196
    max_audio_tokens: int = 128

    def __post_init__(self):
        from chronos.config_schema import normalize_model_dimensions
        resolved = normalize_model_dimensions(vars(self))
        for key in vars(self).keys() & resolved.keys():
            setattr(self, key, resolved[key])

    @classmethod
    def from_config(cls, source):
        raw = dict(source) if isinstance(source, dict) else vars(source)
        values = {f.name: raw[f.name] for f in fields(cls) if f.name in raw}
        if "infer.ram_load_ratio" in raw:
            values["ram_load_ratio"] = raw["infer.ram_load_ratio"]
        return cls(**values)

    @property
    def attention_mode(self) -> str:
        from chronos.config_schema import resolve_recurrent_attention_mode
        return resolve_recurrent_attention_mode(vars(self))

    @property
    def executed_depth(self):
        return self.max_inference_depth if self.recurrent_enabled and self.recurrent_depth > 1 else 1

    @property
    def virtual_layers(self):
        from chronos.config_schema import recurrent_dispatch_budget
        later, _, _ = recurrent_dispatch_budget(self, self.executed_depth)
        return self.num_hidden_layers + later * (self.executed_depth - 1)


def _attn_params(cfg: ArchConfig, layer: int = 0) -> int:
    h, nh, nk, d = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    if cfg.use_hybrid_attention and layer % 2 == 0:
        latent = cfg.kv_latent_dim
        return 2*h*nh*d + h*latent + 2*latent*nk*d + d + latent
    return 2*h*nh*d + 2*h*nk*d + 2*d


def _expert_params(cfg: ArchConfig) -> int:
    return 3 * cfg.hidden_size * cfg.moe_intermediate_size


def parameter_breakdown(cfg: ArchConfig) -> dict[str, int]:
    """Unique allocated tensors, including norms/biases; tied weights counted once."""
    h, layers = cfg.hidden_size, cfg.num_hidden_layers
    image = 3*h*cfg.image_patch_size**2 + 2*h if "image" in cfg.modalities else 0
    mid = max(32, h // 2)
    audio = 400*mid + mid + 5*mid*h + h + 2*h if "audio" in cfg.modalities else 0
    fusion = 4*h*h + 4*h + 2*h + 1 if cfg.modalities else 0
    predictor_hidden = max(1, h // 4)
    # The controller is instantiated even when recurrence is disabled.
    controller = (cfg.recurrent_depth + cfg.recurrent_groups)*h + 2*h + 1 + cfg.recurrent_groups
    return {
        "embedding_and_readout": h*cfg.vocab_size*(1 if cfg.tie_word_embeddings else 2),
        "attention": sum(_attn_params(cfg, i) for i in range(layers)),
        "block_and_final_norms": (2*layers + 1)*h,
        "routers": layers*h*cfg.num_experts if cfg.use_moe else 0,
        "routed_experts": layers*cfg.num_experts*_expert_params(cfg) if cfg.use_moe else 0,
        "shared_experts": layers*cfg.num_shared_experts*_expert_params(cfg) if cfg.use_moe else 0,
        "dense_ffn": layers*3*h*cfg.intermediate_size if not cfg.use_moe else 0,
        "lookahead": h*predictor_hidden + predictor_hidden*cfg.num_experts*(cfg.lookahead_steps+1)*(
            cfg.recurrent_groups if cfg.layer_aware_lookahead else 1),
        "recurrent_controller": controller,
        "image_encoder": image, "audio_encoder": audio, "modality_fusion": fusion,
    }


def total_params(cfg: ArchConfig) -> int:
    return sum(parameter_breakdown(cfg).values())


def active_param_bounds(cfg: ArchConfig) -> tuple[int, int]:
    """Route-dependent unique weight budget, assuming all configured media present.

    Embedding/readout tables use the usual full-table parameter convention.
    Repeated passes can select DIFFERENT experts: report the union bounds,
    rather than claiming top-k physical experts always cover a recurrent token.
    """
    parts = parameter_breakdown(cfg)
    base = sum(parts.values()) - parts["routed_experts"]
    if not (cfg.recurrent_enabled and cfg.recurrent_depth > 1):
        base -= parts["recurrent_controller"]
    if not cfg.use_moe:
        return base, base
    from chronos.config_schema import recurrent_dispatch_budget
    k = cfg.num_experts_per_tok
    low = base + cfg.num_hidden_layers*k*_expert_params(cfg)
    _, _, additional = recurrent_dispatch_budget(cfg, cfg.executed_depth)
    extra = additional * _expert_params(cfg)
    return low, low + extra


def active_params(cfg: ArchConfig) -> int:
    """Lower bound when recurrent passes reuse the same top-k experts."""
    return active_param_bounds(cfg)[0]


def compute_params(cfg: ArchConfig) -> int:
    """Weight-use count, including repeats; NOT FLOPs or unique storage."""
    work = active_params(cfg)
    repeats = cfg.executed_depth - 1
    from chronos.config_schema import recurrent_dispatch_budget
    later, later_k, _ = recurrent_dispatch_budget(cfg, cfg.executed_depth)
    h = cfg.hidden_size
    ffn = ((later_k + cfg.num_shared_experts)*_expert_params(cfg) + h*cfg.num_experts
           if cfg.use_moe else 3*h*cfg.intermediate_size)
    mode = cfg.attention_mode
    for layer in range(cfg.prelude_layers, cfg.prelude_layers + later):
        if mode == "first_only":
            attn = 0                                   # latent-only middle iterations
        elif mode == "shared_first":                   # fresh Q and output projection, iteration-0 K/V
            attn = 2*h*cfg.num_attention_heads*cfg.head_dim + h
        else:                                          # per_iteration recomputes the whole block
            attn = _attn_params(cfg, layer) + h
        work += repeats*(ffn + h + attn)
    return work


def kv_cache_bytes(cfg: ArchConfig, seq_len: int = 1024, batch_size: int = 1) -> int:
    """Persistent tensors, including cached RoPE keys and per-group int8 scales."""
    from chronos.config_schema import recurrent_cache_layout
    layout = recurrent_cache_layout(cfg, cfg.executed_depth)

    def vector_bytes(width):
        if cfg.kv_cache_dtype == "int8":
            group = cfg.kv_quant_group_size or 32
            scales = width // group if width % group == 0 else 1
            return width + 4 * scales
        return width * DTYPE_BYTES.get(cfg.dtype, 4)

    size = 0
    for slot in range(layout.num_slots):
        layer = layout.physical_layer(slot)
        if cfg.use_hybrid_attention and layer % 2 == 0:
            size += seq_len * vector_bytes(cfg.kv_latent_dim)
            if cfg.mla_cache_rope:
                rope = max(1, min(cfg.rope_dim, cfg.head_dim - 1))
                size += seq_len * cfg.num_key_value_heads * vector_bytes(rope)
        else:
            length = min(seq_len, cfg.sliding_window_size) if cfg.use_hybrid_attention else seq_len
            size += length * 2 * cfg.num_key_value_heads * vector_bytes(cfg.head_dim)
    return int(size * batch_size)


def memory_footprint(cfg: ArchConfig, seq_len: int = 1024) -> Dict[str, float]:
    """Static budgets, excluding activations, allocator pools and IO staging peaks.

    Inference and Adam training are separate scenarios. On unified memory the
    same physical allocation must not be added again as both VRAM and RAM.
    """
    byte_width = DTYPE_BYTES.get(cfg.dtype, 4)  # auto: conservative FP32 scenario
    parts = parameter_breakdown(cfg)
    total = sum(parts.values())
    base = total - parts["routed_experts"]
    from chronos.config_schema import expert_budget_pages
    from chronos.lazy_experts import expert_budget
    per_page = cfg.num_hidden_layers * _expert_params(cfg) if cfg.use_moe else 0
    page_bytes = per_page * byte_width
    fast_cap, ram_cap = expert_budget_pages(cfg, page_bytes)
    requested = cfg.resident_experts
    if requested is None:
        requested = expert_budget(cfg, cfg.ram_load_ratio)["effective_expert_budget"]
    warm = max(1, min(cfg.num_experts, ram_cap or cfg.num_experts, int(requested))) if per_page else 0
    resident = min(warm, fast_cap or warm)
    resident_params = resident * per_page
    resident_weights = (base + resident_params)*byte_width
    cold = (parts["routed_experts"] - resident_params)*byte_width
    kv = kv_cache_bytes(cfg, seq_len)
    # Both mixed-precision trainers accumulate gradients in FP32. MLX keeps
    # compute weights and gradients even with the optimizer paged to disk.
    master_width = 4 if byte_width < 4 else 0
    state_width = 8 + master_width
    dense_training = total * (byte_width + 4 + state_width)
    paged = parts["routed_experts"] if cfg.optimizer_paging or cfg.training_paging else 0
    return {
        "total_bytes": total*byte_width, "active_bytes": active_params(cfg)*byte_width,
        "active_params": active_params(cfg), "compute_params": compute_params(cfg),
        "base_weight_bytes": base*byte_width, "resident_expert_bytes": resident_params*byte_width,
        "resident_weight_bytes": resident_weights, "resident_experts_per_layer": resident,
        "cold_bytes": cold, "kv_cache_bytes": kv,
        "vram_estimate_bytes": resident_weights + kv,
        "ram_estimate_bytes": warm * page_bytes,
        "warm_expert_pages": warm, "expert_page_bytes": page_bytes,
        "unified_inference_bytes": base * byte_width + warm * page_bytes + kv,
        "ram_budget_below_page": bool(cfg.ram_budget_mb and cfg.ram_budget_mb * 2**20 < page_bytes),
        "ssd_estimate_bytes": parts["routed_experts"]*byte_width,
        "optimizer_bytes": total*8, "gradient_bytes": total*4,
        "training_state_bytes": dense_training,
        "mlx_master_weight_bytes": total * master_width,
        "mlx_accumulated_gradient_bytes": total*4,
        "mlx_training_state_bytes": dense_training,
        "paged_optimizer_bytes": paged * 8,
        "mlx_resident_optimizer_bytes": (total - paged) * state_width,
        "mlx_resident_training_bytes": dense_training - paged * state_width,
        "mlx_paged_bytes_per_update": paged * state_width,
        "mlx_page_payload_limit": min(paged * state_width, max(1, int(cfg.page_size_mb)) << 20),
        "modality_encoder_bytes": (parts["image_encoder"] + parts["audio_encoder"] + parts["modality_fusion"])*byte_width,
    }


def estimated_decode_tps(cfg: ArchConfig, hit_rate: float = 0.85,
                         ssd_gbps: float = 3.0, vram_gbps: float = 600.0) -> float:
    """Illustrative bandwidth-only model, not a hardware benchmark."""
    byte_width = DTYPE_BYTES.get(cfg.dtype, 4)
    compute = compute_params(cfg)*byte_width / max(vram_gbps*1e9, 1)
    misses = ((1-hit_rate)*_expert_params(cfg)*byte_width*cfg.num_hidden_layers*cfg.num_experts_per_tok
              / max(ssd_gbps*1e9, 1)) if cfg.use_moe else 0
    return 1 / max(compute + misses, 1e-6)


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def fmt_params(n: int) -> str:
    if n >= 1e9:
        return f"{n/1e9:.2f} B"
    if n >= 1e6:
        return f"{n/1e6:.2f} M"
    if n >= 1e3:
        return f"{n/1e3:.2f} K"
    return str(n)
