"""MLX Metal full-model backward smoke and paired timings for one recurrent MLA layer."""
import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import torch
from mlx.utils import tree_flatten
from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.mlx.model import ChronosMLXModel
from chronos.mlx.attention import MLAAttentionMLX
from chronos.mlx.training.trainer import lm_ce, _chronos_regularized_loss, real_token_mask


def layer_benchmark(layer, hidden_size):
    results = {}
    for length in (512, 4096, 16384):
        x = mx.random.normal((1, length, hidden_size)).astype(mx.bfloat16)
        mx.eval(x)
        def loss(attn, reuse):
            a, _, kv = attn(x, return_shared_kv=True, share_projected=reuse)
            b, _ = attn(x + a, kv_override=kv)
            c, _ = attn(x + b, kv_override=kv)
            return mx.mean(mx.square(c.astype(mx.float32)))
        grad = nn.value_and_grad(layer, loss)
        times = {False: [], True: []}
        values = {}
        for repeat in range(8):
            for reuse in ((False, True) if repeat % 2 == 0 else (True, False)):
                start = time.perf_counter()
                value, grads = grad(layer, reuse)
                mx.eval(value, grads)
                elapsed = time.perf_counter() - start
                values[reuse] = value.item()
                if repeat:
                    times[reuse].append(1000 * elapsed)
        results[length] = dict(separate_ms=times[False], shared_ms=times[True],
                               separate_median_ms=statistics.median(times[False]),
                               shared_median_ms=statistics.median(times[True]),
                               separate_loss=values[False], shared_loss=values[True])
        print('MLA', length, results[length], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.random.seed(63)
    spec = json.loads(args.spec.read_text())
    cfg = ChronosConfig(**spec['model_config'])
    pt = ChronosForCausalLM(cfg)
    pt.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
    model = ChronosMLXModel.from_chronos_pytorch(pt, cfg, dtype='bfloat16').train()
    del pt
    mx.eval(model.parameters())
    layer = next(block.self_attn for block in model.layers[1:-1] if isinstance(block.self_attn, MLAAttentionMLX))
    result = dict(device=mx.device_info()['device_name'], mlx=mx.__version__,
                  precision='bfloat16', kernel=layer_benchmark(layer, cfg.hidden_size), full_steps=[])
    args.output.write_text(json.dumps(result, indent=2))
    def loss(model, ids, labels):
        ce, lookahead, _ = lm_ce(model, ids, labels, aligned=True)
        return _chronos_regularized_loss(model, ce, lookahead, cfg, token_mask=real_token_mask(labels), input_ids=ids)
    grad = nn.value_and_grad(model, loss)
    for rows, length in ((16, 512), (2, 4096), (1, 16384)):
        # The optimizer/checkpoint is untouched. Artificial labels measure kernel execution only.
        tokens = mx.random.randint(7, cfg.vocab_size, (rows, length + 1))
        mx.eval(tokens)
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        value, grads = grad(model, tokens[:, :-1], tokens[:, 1:])
        mx.eval(value, grads)
        elapsed = time.perf_counter() - start
        peak = mx.get_peak_memory()
        flat = [v.astype(mx.float32) for _, v in tree_flatten(grads)]
        finite = mx.stack([mx.all(mx.isfinite(v)) for v in flat]).all().item()
        norm = mx.sqrt(mx.stack([mx.sum(v * v) for v in flat]).sum()).item()
        record = dict(shape=[rows, length], regularized_loss=value.item(), finite=finite,
                      gradient_norm=norm, seconds=elapsed, mlx_peak_bytes=peak)
        result['full_steps'].append(record)
        print(record, flush=True)
        args.output.write_text(json.dumps(result, indent=2))
        del grads, flat
        if not finite or norm <= 0:
            raise ValueError('Invalid gradient')


if __name__ == '__main__':
    main()
