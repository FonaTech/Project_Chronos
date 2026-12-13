"""Compare real incremental and whole-prefix decoding at and beyond the SWA boundary.

Each test uses the same next-token inputs. Persistent cache bytes count tensor
payload only. The unshared column is calculated from the configured maximum
depth per physical layer. It is a storage comparison, not a second model score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .train import ROOT, validation_rows
else:
    from train import ROOT, validation_rows


def storage(config, length, cache, dtype):
    from chronos.mlx.kv_quant import entry_nbytes
    from chronos.config_schema import recurrent_dispatch_budget
    from ui.estimator import ArchConfig, kv_cache_bytes
    arch = ArchConfig.from_config(config)
    arch.dtype = dtype
    assert arch.attention_mode in ("shared_first", "first_only") and arch.use_hybrid_attention
    assert len(cache) == arch.num_hidden_layers
    per_layer = [entry_nbytes(entry) for entry in cache]
    assert sum(per_layer) == kv_cache_bytes(arch, length)
    for li, entry in enumerate(cache):
        if li % 2 == 0:
            assert entry[0].shape == (1, length, arch.kv_latent_dim)
            assert len(entry) == 1 + int(arch.mla_cache_rope)
        else:
            assert entry[0].shape == entry[1].shape
            assert entry[0].shape[1] == min(length, arch.sliding_window_size)
            assert int(entry[2]) == length
    depth = arch.executed_depth
    groups, _, _ = recurrent_dispatch_budget(arch, depth)
    loop = per_layer[arch.prelude_layers:arch.prelude_layers + groups]
    unshared = sum(per_layer) + (depth - 1) * sum(loop)
    return dict(tokens=length, slots=len(cache), bytes=sum(per_layer), by_layer=per_layer,
                hypothetical_one_slot_per_call=unshared, maximum_calls=arch.virtual_layers)


def streaming(model, ids, steps, dtype):
    import mlx.core as mx
    from chronos.mlx.kv_quant import cache_arrays
    length = ids.shape[1]
    _, _, kv = model(ids[:, :-steps], logits_to_keep=1)
    mx.eval(cache_arrays(kv))
    outputs = []
    for j in range(length-steps, length):
        scores, _, kv = model(ids[:, j:j+1], cache=kv, logits_dtype=mx.float32)
        mx.eval(scores, cache_arrays(kv))
        outputs.append(np.asarray(scores[0, 0]))
    return np.stack(outputs), storage(model.config, length, kv, dtype)


def difference(reference, observed):
    """Distributional error on the same positions, including near-tied argmax changes."""
    if not np.isfinite(reference).all() or not np.isfinite(observed).all():
        raise ValueError("non-finite next-token logit")
    def logs(scores):
        x = scores.astype(np.float64)
        x -= x.max(axis=-1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
    a, b = logs(reference), logs(observed)
    kl = (np.exp(a) * (a-b)).sum(axis=-1)
    return dict(max_abs=float(np.max(np.abs(reference-observed))),
                rmse=float(np.sqrt(np.mean((reference.astype(np.float64) - observed)**2))),
                mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                same_greedy=int(np.sum(a.argmax(-1) == b.argmax(-1))), predictions=len(reference))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "confirm"), default="dev")
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    p.add_argument("--modes", nargs="+", choices=["auto", "int8"], default=["auto", "int8"])
    args = p.parse_args()
    if args.steps < 1 or min(args.lengths) <= args.steps:
        p.error("lengths must exceed the positive incremental decode length")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    from chronos.config_schema import file_sha256
    from chronos.model.checkpoint import chronos_config_from_checkpoint
    from chronos.mlx.training.trainer import _load_mlx_from_checkpoint
    mx.set_cache_limit(512 * 2**20)
    path = str(args.checkpoint)
    config, _ = chronos_config_from_checkpoint(path)
    lengths = sorted({x for x in args.lengths if x <= config.max_position_embeddings})
    if not lengths:
        p.error("no usable test length")
    samples = list(validation_rows(args.data, max(lengths), 1, args.split))
    digest = hashlib.sha256(b"".join(x.tobytes() for _, x in samples)).hexdigest()
    record = dict(weights=file_sha256(path), data_sha256=digest, split=args.split, dtype=args.dtype,
                  steps=args.steps, window=config.sliding_window_size, device=mx.device_info()["device_name"],
                  layers=config.num_hidden_layers, sources=[name for name, _ in samples], modes={})
    references = {}
    for mode in dict.fromkeys(["auto", *args.modes]):
        cfg, _ = chronos_config_from_checkpoint(path)
        cfg.kv_cache_dtype = mode
        model = _load_mlx_from_checkpoint(cfg, path, args.dtype)
        model.eval()
        record["modes"][mode] = {}
        for length in lengths:
            observed, inventory = [], None
            mx.reset_peak_memory()
            for source, rows in samples:
                ids = mx.array(rows[:, :length])
                if mode == "auto":
                    logits, _, kv = model(ids, logits_to_keep=args.steps, logits_dtype=mx.float32)
                    references[source, length] = np.asarray(logits[0]).copy()
                    del logits, kv
                values, current = streaming(model, ids, args.steps, args.dtype)
                if inventory is not None:
                    assert current == inventory
                inventory = current
                observed.append(values)
            ref = np.concatenate([references[s, length] for s, _ in samples])
            metrics = difference(ref, np.concatenate(observed))
            record["modes"][mode][length] = dict(**inventory, **metrics, audit_peak_mlx_bytes=mx.get_peak_memory())
            print(mode, length, inventory["bytes"], metrics, flush=True)
        del model
        mx.clear_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
