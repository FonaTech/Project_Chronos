"""Run in a Chronos checkout to compare packed gradients with and without recomputation."""
import json
import runpy
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from chronos.mlx.training.compiled import make_grad_fn
from chronos.mlx.training.trainer import _ce_stage_loss


def main():
    mx.set_default_device(mx.cpu)
    fixture = runpy.run_path(str(Path('tests/test_long_context.py')))
    results = []
    for block in (0, 8):
        cfg = fixture['_config'](document_masking=True, attention_block_size=block, rope_layout='per_head')
        ids, labels = fixture['_batch'](cfg, s=40)
        ids = mx.where(mx.arange(40)[None, :] % 11 == 3, 0, ids)
        runs = []
        for checkpoint in (False, True):
            cfg.activation_checkpointing = checkpoint
            model = fixture['_model'](cfg)
            value, grads = make_grad_fn(model, _ce_stage_loss, mode='off')(model, ids, labels)
            mx.eval(value, grads)
            runs.append((value.item(), dict(tree_flatten(grads))))
        delta, param = max((fixture['_rel'](a, runs[1][1][name]), name) for name, a in runs[0][1].items())
        results.append(dict(block=block, loss_plain=runs[0][0], loss_recomputed=runs[1][0],
                            max_parameter_relative_error=delta, param=param))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
