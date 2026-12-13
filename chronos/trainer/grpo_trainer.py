"""
chronos/trainer/grpo_trainer.py — Stage 5 GRPO trainer (self-contained).

Group Relative Policy Optimization for Chronos. Unlike minimind's
train_grpo.py which depends on a rollout engine + external reward model
+ sglang, this trainer is self-contained:

  - Rollouts use ``model.generate`` (HF-style) with sampling temperature.
  - Reward is a toy function (length + vocab purity + repetition penalty)
    pluggable via ``reward_fn``.
  - Reference model is a frozen deep-copy of the starting model (same
    idea as our DPO trainer).

Loss:
    For each prompt p, sample G completions {y_i}.
    advantages   = (r_i - mean(r_group)) / (std(r_group) + eps)
    per_token_lp = log π_θ(y_i | p)                         # current policy
    per_token_lp_ref = log π_ref(y_i | p)                   # stop-grad
    kl           = π_ratio^{-1}·exp(lp_ref - lp) - (lp_ref - lp) - 1   (k3)
    L = -E[ advantage · lp_π ] + β · E[kl]
"""
from __future__ import annotations

import os
import time
from copy import deepcopy
from typing import Callable, List, Tuple

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from chronos.model.kernel import Logger

from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.model.temporal_loss import real_token_mask_torch
from chronos.trainer.supervised import supervised_forward, update_backward
from chronos.trainer.loss_mixin import (
    chronos_loss_term,
    capture_reference_routing,
)
from chronos.model.checkpoint import save_state_dict_with_config
from chronos.trainer.device_utils import (
    autocast_context,
    configure_cpu_threads,
    dataloader_kwargs,
    grad_scaler,
    runtime_summary,
)
from chronos.trainer.paged_store import PagedTrainingController


from chronos.trainer.reward import ToyReward, build_reward_fn  # noqa: F401


# Toy vocabulary mirrors tests/fixtures/generate_tiny_alignment_data.py
TOY_VOCAB = {
    "the", "quick", "brown", "fox", "machine", "learning", "model", "expert",
    "router", "cluster", "memory", "cache", "prefetch", "latency", "throughput",
    "tensor", "training", "inference", "decode", "weight", "gradient",
    "softmax", "attention", "layer", "embedding", "vocab", "sequence",
    "loss", "optimizer", "epoch", "batch", "step", "token", "logit",
    "minimind", "chronos", "hybrid", "mixture", "of", "experts", "sparse",
    "dense", "neural", "network", "transformer", "rope", "rotary", "kv",
}


def default_reward(prompt: str, response_tokens: List[int], tokenizer, target_len: int = 24) -> float:
    """Backward-compat wrapper; prefer chronos.trainer.reward.ToyReward."""
    return ToyReward(target_len=target_len, vocab=TOY_VOCAB)(prompt, response_tokens, tokenizer)


class ChronosGRPOTrainer:
    def __init__(
        self,
        model: ChronosForCausalLM,
        config: ChronosConfig,
        args,
        tokenizer,
        reward_fn: Callable = None,
    ):
        self.model = model
        self.config = config
        self.args = args
        self.tokenizer = tokenizer
        self.device = args.device
        self.beta = float(getattr(args, "beta", 0.04))
        self.num_generations = int(getattr(args, "num_generations", 4))
        self.max_gen_len = int(getattr(args, "max_gen_len", 24))
        self.temperature = float(getattr(args, "temperature", 1.0))
        self.reward_fn = reward_fn or default_reward

        configure_cpu_threads(
            getattr(args, "cpu_threads", None),
            budget_percent=getattr(args, "cpu_budget_percent", 100),
        )
        self.autocast_ctx = autocast_context(self.device, getattr(args, "dtype", "float32"))
        self.scaler = grad_scaler(self.device, getattr(args, "dtype", "float32"))
        summary = runtime_summary(self.device, getattr(args, "dtype", "float32"))
        Logger(
            "Runtime: "
            f"device={summary.device} type={summary.device_type} dtype={summary.dtype} "
            f"cpu_threads={summary.cpu_threads} autocast={summary.autocast} scaler={summary.scaler}"
        )
        from chronos.trainer.optim_utils import build_configured_optimizer
        self.optimizer = build_configured_optimizer(
            model, config, lr=args.learning_rate,
            weight_decay=float(getattr(args, "weight_decay", 0.01)),
        )

        self.ref_model = model.__class__(config).to(self.device)
        self.ref_model.load_state_dict(model.state_dict(), strict=False)
        self.ref_model.eval().requires_grad_(False)
        self._router_ref = None
        # One compute dtype end to end; FP32 masters live in the optimizer.
        from chronos.trainer.precision_training import apply_training_precision
        apply_training_precision(self, models=(self.ref_model,))
        self.paged_training = PagedTrainingController(self.model, config)

    def set_calibration_batch(self, x: torch.Tensor):
        self._router_ref = capture_reference_routing(self.model, x, self.device)

    # ── rollout ──────────────────────────────────────────────────

    def _rollout(self, prompt_ids: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
        """Sample a single completion. Returns (full_ids [1, P+L], response_len)."""
        from chronos.trainer.paged_store import training_evaluation
        with training_evaluation(self.model, self.device) as masks:
            ids = prompt_ids.clone().to(self.device)
            past = None
            generated: List[int] = []
            for _ in range(self.max_gen_len):
                out = self.model(
                    ids if past is None else ids[:, -1:],
                    past_key_values=past, use_cache=True, logits_to_keep=1,
                    available_expert_masks=masks,
                )
                outputs = out[0] if isinstance(out, tuple) else out
                past = outputs.past_key_values
                logits = outputs.logits[:, -1, :] / max(self.temperature, 1e-6)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, next_id], dim=-1)
                generated.append(int(next_id.item()))
                if next_id.item() == self.tokenizer.eos_token_id:
                    break
        return ids, generated

    # ── core step ────────────────────────────────────────────────

    def train_step(self, prompt_text: str, step: int, total_steps: int):
        # Tokenize prompt
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False, add_generation_prompt=True,
        )
        prompt_ids = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.args.max_seq_len,
        ).input_ids.to(self.device)

        # Generate G completions, compute rewards
        trajectories: List[Tuple[torch.Tensor, int, float]] = []
        for _ in range(self.num_generations):
            full_ids, gen_tokens = self._rollout(prompt_ids)
            r = self.reward_fn(prompt_text, gen_tokens, self.tokenizer)
            trajectories.append((full_ids, len(gen_tokens), r))

        rewards = torch.tensor([t[2] for t in trajectories], device=self.device)
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False).clamp_min(1e-6))

        # Build a padded batch of full sequences for the policy update
        max_len = max(t[0].shape[1] for t in trajectories)
        pad_id = self.tokenizer.pad_token_id or 0
        ids_batch = torch.full(
            (len(trajectories), max_len), pad_id, dtype=torch.long, device=self.device,
        )
        response_mask = torch.zeros(
            (len(trajectories), max_len), dtype=torch.float, device=self.device,
        )
        prompt_len = prompt_ids.shape[1]
        for i, (full, glen, _) in enumerate(trajectories):
            L = full.shape[1]
            ids_batch[i, :L] = full[0]
            response_mask[i, prompt_len:L] = 1.0

        token_mask = real_token_mask_torch(ids_batch.masked_fill(response_mask == 0, -100))
        with supervised_forward(self, step, total_steps), self.autocast_ctx:
            paged_masks = self.paged_training.masks_for_forward(self.device)
            result = self.model(ids_batch, token_mask=token_mask, available_expert_masks=paged_masks)
            outputs, lookahead_probs = result.legacy_tuple()
            log_probs = F.log_softmax(outputs.logits[:, :-1, :], dim=-1)
            target = ids_batch[:, 1:]
            lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # [G, L-1]
            mask = response_mask[:, 1:]

            with torch.no_grad():
                ref_out = self.ref_model(ids_batch, logits_dtype=torch.float32)
                ref_outputs = ref_out[0] if isinstance(ref_out, tuple) else ref_out
                ref_lp = F.log_softmax(ref_outputs.logits[:, :-1, :], dim=-1).gather(
                    -1, target.unsqueeze(-1)
                ).squeeze(-1)

            # k3 KL estimator (Schulman 2020)
            log_ratio = (ref_lp - lp).masked_fill(mask == 0, 0.0)
            kl_per_tok = (log_ratio.exp() - log_ratio - 1.0) * mask
            kl = kl_per_tok.sum() / mask.sum().clamp_min(1.0)

            # Advantage-weighted policy gradient (per-sequence)
            seq_lp = (lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pg_loss = -(adv.detach() * seq_lp).mean()
            base = pg_loss + self.beta * kl

            metrics = {}
            loss = chronos_loss_term(
                self.model, base, lookahead_probs, self.config,
                aux_loss=outputs.aux_loss, input_ids=ids_batch, token_mask=token_mask,
                router_ref=self._router_ref, metrics=metrics,
            )

        update_backward(self, loss, 1, 1, token_mask, step, total_steps)
        return {
            "loss": float(loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "mean_reward": float(rewards.mean().item()),
            "la": float(metrics.get("lookahead", 0.0)),
            "anchor": float(metrics.get("anchor", 0.0)),
        }

    def train_epoch(self, epoch, prompts: List[str], iters, start_step=0, max_steps=None):
        self.model.train()
        cap = int(max_steps) if max_steps is not None else None
        total_steps = self.args.epochs * iters
        if cap is not None:
            total_steps = min(total_steps, cap)
        for step, prompt in enumerate(prompts, start=1):
            global_step = int(start_step) + step
            if cap is not None and global_step > cap:
                break
            if step > iters:
                break
            stats = self.train_step(prompt, global_step, total_steps)
            if step % self.args.log_interval == 0 or step == iters:
                lr = self.optimizer.param_groups[-1]["lr"]
                Logger(
                    f"[GRPO] Epoch[{epoch+1}/{self.args.epochs}]({step}/{iters}) "
                    f"loss:{stats['loss']:.4f} pg:{stats['pg_loss']:.4f} "
                    f"kl:{stats['kl']:.4f} r:{stats['mean_reward']:.3f} "
                    f"la:{stats['la']:.4f} anchor:{stats['anchor']:.4f} lr:{lr:.2e}"
                )

    def _save(self, epoch, step):
        os.makedirs(self.args.save_dir, exist_ok=True)
        ckp = os.path.join(self.args.save_dir, f"grpo_{self.config.hidden_size}_moe.pth")
        self.model.eval()
        save_state_dict_with_config(self.model, ckp, self.config,
                                    tokenizer_path=getattr(self.args, "tokenizer_path", None), stage="grpo")
        self.model.train()


def load_grpo_prompts(data_path: str, max_prompts: int = None) -> List[str]:
    import json
    prompts = []
    with open(data_path) as f:
        for line in f:
            row = json.loads(line)
            # Extract first user message
            for msg in row.get("conversations", []):
                if msg.get("role") == "user":
                    prompts.append(msg["content"])
                    break
            if max_prompts and len(prompts) >= max_prompts:
                break
    return prompts


def load_grpo_prompt_records(data_path: str, max_prompts: int = None) -> list:
    """Like ``load_grpo_prompts``, but a record that carries image/audio
    (``image``/``audio``/``*_embeds`` or a ``modalities`` dict) is returned as
    ``{"prompt": str, "record": dict}`` so the trainer can resolve its media
    lazily, once per step; text-only records stay plain strings."""
    import json
    from chronos.data.flexible_dataset import detect_modalities
    out = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("conversations") or row.get("messages") or []
            prompt = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
            if prompt is None and isinstance(row.get("prompt"), str):
                prompt = row["prompt"]
            if prompt is None:
                continue
            out.append({"prompt": prompt, "record": row} if detect_modalities(row) else prompt)
            if max_prompts and len(out) >= max_prompts:
                break
    return out
