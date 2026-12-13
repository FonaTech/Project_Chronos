import os
import time
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader

from chronos.model.kernel import Logger, is_main_process, save_resume_state, setup_seed
from chronos.trainer.supervised import supervised_backward, supervised_forward
from chronos.data.flexible_dataset import (
    FlexibleDataset as PretrainDataset,
    StreamingSFTDataset as SFTDataset,
)

from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.trainer.loss_mixin import (
    chronos_loss_term, collect_router_probs,
)
from chronos.model.checkpoint import save_state_dict_with_config
from chronos.trainer.device_utils import (
    autocast_context,
    configure_cpu_threads,
    grad_scaler,
    runtime_summary,
)
from chronos.trainer.paged_store import PagedTrainingController


class ChronosTrainer:
    """
    Training orchestrator for Project Chronos.

    Pretraining loop (native kernel utilities) that injects:
    - temporal_locality_loss via λ2 * ||E_t - E_{t-1}||^2
    - load_balance_loss via λ1 (already computed inside ChronosMOEFeedForward)
    - LookaheadRouter accuracy logging
    """

    def __init__(self, config: ChronosConfig, args):
        self.config = config
        self.args = args
        self.device = args.device
        seed = getattr(args, "seed", None)
        if seed is not None:
            setup_seed(int(seed))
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

        self.model = ChronosForCausalLM(config).to(self.device)
        self.paged_training = PagedTrainingController(self.model, config)
        from chronos.trainer.optim_utils import build_configured_optimizer
        self.optimizer = build_configured_optimizer(
            self.model, config, lr=args.learning_rate,
            weight_decay=float(getattr(args, "weight_decay", 0.01)),
        )
        # One compute dtype end to end; FP32 masters live in the optimizer.
        from chronos.trainer.precision_training import apply_training_precision
        apply_training_precision(self, models=())

    def _collect_router_probs(self) -> torch.Tensor:
        """Gather last_router_probs from all MoE layers → [B, S, L, E]."""
        return collect_router_probs(self.model)

    def train_step(self, input_ids, labels, step, total_steps, *, modality_inputs=None, modality_mask=None):
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        if modality_inputs:
            modality_inputs = {k: v.to(self.device) for k, v in modality_inputs.items()}
        if modality_mask is not None:
            modality_mask = modality_mask.to(self.device)

        with supervised_forward(self, step, total_steps), self.autocast_ctx:
            paged_masks = self.paged_training.masks_for_forward(self.device)
            result = self.model(
                input_ids, labels=labels, loss_only=True,
                modality_inputs=modality_inputs, modality_mask=modality_mask,
                available_expert_masks=paged_masks,
            )
            outputs, lookahead_probs = result.legacy_tuple()
            ce_loss = outputs.loss
            aux_loss = outputs.aux_loss

            metrics = {}
            loss = chronos_loss_term(
                self.model, ce_loss, lookahead_probs, self.config,
                aux_loss=aux_loss, input_ids=input_ids, labels=labels,
                metrics=metrics,
            )

        supervised_backward(self, loss, labels, step, total_steps)
        return loss.item(), ce_loss.item(), aux_loss.item(), float(metrics.get("lookahead", 0.0))

    def train_epoch(self, epoch, loader, iters, start_step=0, wandb=None, max_steps=None):
        self.model.train()
        start_time = time.time()
        cap = int(max_steps) if max_steps is not None else None
        total_steps = self.args.epochs * iters
        if cap is not None:
            total_steps = min(total_steps, cap)

        for local_step, batch in enumerate(loader, start=1):
            if local_step > iters:
                break
            step = int(start_step) + local_step
            if cap is not None and step > cap:
                break
            if isinstance(batch, dict):
                input_ids, labels = batch["input_ids"], batch["labels"]
                media, media_mask = batch.get("modality_inputs"), batch.get("modality_mask")
            else:
                input_ids, labels = batch
                media = media_mask = None
            loss, ce_loss, aux_loss, la_loss = self.train_step(
                input_ids, labels, step, total_steps,
                modality_inputs=media, modality_mask=media_mask,
            )

            if local_step % self.args.log_interval == 0 or local_step == iters:
                elapsed = time.time() - start_time
                eta = elapsed / max(local_step, 1) * (iters - local_step) // 60
                lr = self.optimizer.param_groups[-1]['lr']
                Logger(
                    f'Epoch:[{epoch+1}/{self.args.epochs}]({local_step}/{iters}) '
                    f'loss:{loss:.4f} ce:{ce_loss:.4f} aux:{aux_loss:.4f} '
                    f'la:{la_loss:.4f} lr:{lr:.2e} eta:{eta:.1f}min'
                )
                if wandb:
                    wandb.log({
                        "loss": loss, "ce_loss": ce_loss, "aux_loss": aux_loss,
                        "lookahead_loss": la_loss, "lr": lr,
                    })

            # Checkpoints contain completed updates. Defer an interval that
            # falls inside an accumulation window to the next commit.
            interval = int(self.args.save_interval or 0)
            if (interval and step % interval == 0) or local_step == iters or step == total_steps:
                self._save_pending = True
            if getattr(self, "_save_pending", False) and not self._pending_micro and is_main_process():
                self._save_pending = False
                self._save(epoch, step, wandb)

    def _save(self, epoch, step, wandb=None):
        self.model.eval()
        os.makedirs(self.args.save_dir, exist_ok=True)
        ckp = f'{self.args.save_dir}/chronos_{self.config.hidden_size}_moe.pth'
        save_state_dict_with_config(
            self.model,
            ckp,
            self.config,
            tokenizer_path=getattr(self.args, "tokenizer_path", None), stage="chronos",
        )
        # Resume state only; the release checkpoint above keeps its dtype
        # policy (BF16 stays BF16) and is not rewritten here.
        save_resume_state(
            f'{self.args.save_dir}/chronos_{self.config.hidden_size}_moe_resume.pth',
            model=self.model, optimizer=self.optimizer, epoch=epoch, step=step,
            scaler=self.scaler, wandb_id=getattr(wandb, 'id', None) if wandb else None,
        )
        self.model.train()
