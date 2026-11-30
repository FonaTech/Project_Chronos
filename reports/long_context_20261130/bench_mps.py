"""Run a PyTorch Metal BF16 backward on the same model and lengths as the MLX smoke."""
import argparse
import json
import time
from pathlib import Path

import torch
from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.trainer.loss_mixin import chronos_loss_term


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS device required')
    spec = json.loads(args.spec.read_text())
    cfg = ChronosConfig(**spec['model_config'])
    model = ChronosForCausalLM(cfg)
    model.load_state_dict(torch.load(args.weights, weights_only=True, map_location='cpu'), strict=True)
    model.to('mps', dtype=torch.bfloat16).train()
    torch.manual_seed(63)
    records = []
    for rows, length in ((16, 512), (2, 4096), (1, 16384)):
        # Native Transformers semantics shift labels once inside forward.
        ids = torch.randint(7, cfg.vocab_size, (rows, length), device='mps')
        model.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        start = time.perf_counter()
        out = model(ids, labels=ids, loss_only=True)
        value = chronos_loss_term(model, out.loss, out.lookahead_probs, cfg,
                                  aux_loss=out.aux_loss, input_ids=ids, labels=ids)
        value.backward()
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.stack([g.float().norm() for g in grads]).norm().item()
        row = dict(shape=[rows, length], seconds=elapsed, regularized_loss=value.item(), gradient_norm=norm)
        records.append(row)
        args.output.write_text(json.dumps(dict(device='mps', torch=torch.__version__, precision='bfloat16',
                                               full_steps=records), indent=2))
        print(row, flush=True)
        if not 0 < norm < float('inf'):
            raise ValueError('Invalid gradient')
        del grads, out, value


if __name__ == '__main__':
    main()
