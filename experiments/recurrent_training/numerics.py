"""Isolated arithmetic checks on the installed kernels and an archived checkout."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def error(value, reference):
    a, b = [np.asarray(x, dtype=np.float64) for x in (value, reference)]
    return dict(relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                different=int((a != b).sum()), elements=int(a.size))


def shared_adjoint(backend, kind, precision="bfloat16"):
    """Eight uses of one differentiable cache, exact V-projection derivative.

    Single-token attention has mass one. Input, latent, projected V and
    output are all ones. Equal-and-opposite endpoint derivatives leave only
    six small increments. Summing them at unit magnitude in the activation
    dtype can erase all six. Each increment is itself exactly representable.
    """
    from chronos.model.config import ChronosConfig
    cfg = ChronosConfig(architecture_version=3, hidden_size=32, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=4, vocab_size=64,
                        recurrent_depth=8, prelude_layers=1, coda_layers=1,
                        kv_latent_dim=32, rope_dim=4, rope_layout="per_head", dropout=0.,
                        rms_norm_eps=1e-6, max_position_embeddings=32, sliding_window_size=8)
    coefficients = [1.] + [2.**(-10 if precision == "bfloat16" else -13)] * 6 + [-1.]
    expected = sum(coefficients)
    if backend == "torch":
        import torch
        from chronos.model.hybrid_attention import MLAAttention, SlidingWindowAttention
        dtype = getattr(torch, precision)
        net = (MLAAttention if kind == "mla" else SlidingWindowAttention)(cfg).to(dtype).train()
        with torch.no_grad():
            for name in ("v_proj", "o_proj", "kv_down_proj"):
                if hasattr(net, name):
                    getattr(net, name).weight.copy_(torch.eye(32, dtype=dtype))
        opts = {"share_projected": True} if "share_projected" in inspect.signature(net.forward).parameters else {}
        x = torch.ones((1, 1, 32), dtype=dtype)
        y, _, shared = net(x, None, return_shared_kv=True, **opts)
        outputs = [y, *(net(x, None, kv_override=shared)[0] for _ in coefficients[1:])]
        assert torch.stack(outputs).eq(1).all()
        sum(t.float().sum() * c for t, c in zip(outputs, coefficients)).backward()
        gradient = net.v_proj.weight.grad.float().numpy()
    else:
        import mlx.core as mx
        import mlx.nn as nn
        from chronos.mlx.attention import MLAAttentionMLX, SlidingWindowAttentionMLX
        dtype = getattr(mx, precision)
        net = (MLAAttentionMLX if kind == "mla" else SlidingWindowAttentionMLX)(cfg)
        net.set_dtype(dtype)
        net.train()
        for name in ("v_proj", "o_proj", "kv_down_proj"):
            if hasattr(net, name):
                getattr(net, name).weight = mx.eye(32, dtype=dtype)
        opts = {"share_projected": True} if "share_projected" in inspect.signature(net.__call__).parameters else {}

        def loss(layer, x):
            y, _, shared = layer(x, return_shared_kv=True, **opts)
            outputs = [y, *(layer(x, kv_override=shared)[0] for _ in coefficients[1:])]
            return sum(t.astype(mx.float32).sum() * c for t, c in zip(outputs, coefficients)), mx.stack(outputs)

        (_, ys), grads = nn.value_and_grad(net, loss)(net, mx.ones((1, 1, 32), dtype=dtype))
        assert mx.all(ys == 1).item()
        gradient = np.asarray(grads["v_proj"]["weight"].astype(mx.float32))
    return dict(expected=expected, minimum=float(gradient.min()), maximum=float(gradient.max()),
                coefficients=coefficients, **error(gradient, np.full_like(gradient, expected)))


def worker(source):
    sys.path.insert(0, str(source.resolve()))
    import torch
    import mlx.core as mx
    from chronos.mlx import model, chunked_ce
    from chronos.mlx.training.telemetry import code_fingerprint
    from chronos.model import precision_ops
    from chronos.model.config import ChronosConfig
    from chronos.model.recurrent import RecurrentController

    torch.set_num_threads(2)
    mx.set_cache_limit(512 << 20)
    result = dict(code=code_fingerprint()["sha256"], device=mx.device_info()["device_name"],
                  torch=torch.__version__, mlx=mx.__version__)
    embedding = getattr(precision_ops, "TokenEmbedding", torch.nn.Embedding)
    table = embedding(7, 4, dtype=torch.bfloat16)
    ids = torch.ones((128, 64), dtype=torch.long)
    table(ids).sum().backward()
    lookup = getattr(model, "_lookup_tokens", lambda w, i: w[i])
    inputs = mx.ones((128, 64), dtype=mx.int32)
    grad = mx.grad(lambda w: lookup(w, inputs).astype(mx.float32).sum())(mx.zeros((7, 4), mx.bfloat16))
    result["repeated_row_bf16"] = dict(expected=ids.numel(), torch_cpu=table.weight.grad[1, 0].item(),
                                       mlx_metal=float(grad[1, 0].item()))
    result["shared_value_bf16"] = {
        f"{backend}_{kind}": shared_adjoint(backend, kind)
        for backend in ("torch", "mlx") for kind in ("swa", "mla")
    }
    rng = torch.Generator().manual_seed(9)
    x, y = [torch.randn(65536, generator=rng).bfloat16() for _ in range(2)]
    result["interpolation_bf16"] = []
    for step in (.25, .8984375, 1.):
        cfg = ChronosConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=64, recurrent_depth=4, rope_dim=4,
                            prelude_layers=1, coda_layers=1, recurrent_dt_init=step,
                            recurrent_dt_min=step if step == 1 else .05, recurrent_dt_max=1.)
        ctrl = RecurrentController(cfg).bfloat16()
        measured = ctrl.contract(x, y, 0)
        exact = ((1-step)*x.double() + step*y.double()).bfloat16()
        result["interpolation_bf16"].append(dict(dt=step, fixed=step == 1,
                **error(measured.detach().float().numpy(), exact.float().numpy())))

    loss = getattr(chunked_ce, "fused_chunked_ce", chunked_ce.chunked_lm_loss)
    result["offset"] = dict(logit=2**25, classes=7, expected=math.log(7),
                            ce=loss(mx.ones((1, 3, 1)), mx.full((7, 1), 2.**25),
                                    mx.array([[1, 2, 6]]), chunk=2).item())

    # Run the production loss on a full training-sized microbatch. Use
    # one FP32 matmul and one dense softmax as an independent oracle.
    n, vocab, width, chunk = 8192, 32768, 160, 1024
    mx.random.seed(135)
    h = mx.random.normal((n, width), dtype=mx.bfloat16)
    w = (mx.random.normal((vocab, width)) * .05).astype(mx.bfloat16)
    y = mx.random.randint(0, vocab, (n,))
    digest = hashlib.sha256()
    for t in (h, w, y):
        digest.update(np.asarray(t.astype(mx.float32)).tobytes())

    def dense(hidden, weight):
        z = hidden @ weight.T
        return (mx.logsumexp(z, axis=-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0]).mean()

    compiled = mx.compile(mx.value_and_grad(lambda a, b: loss(a, b, y, chunk=chunk), argnums=(0, 1)))
    actual, (dh, dw) = compiled(h, w)
    mx.eval(actual, dh, dw)
    ref, (rh, rw) = mx.value_and_grad(dense, argnums=(0, 1))(h.astype(mx.float32), w.astype(mx.float32))
    mx.eval(ref, rh, rw)
    result["readout_bf16"] = dict(rows=n, vocab=vocab, width=width, chunk=chunk, seed=135,
            implementation=loss.__name__, input_sha256=digest.hexdigest(), ce=actual.item(), reference=ref.item())
    for key, actual, expected in (("hidden", dh, rh), ("head", dw, rw)):
        observed = np.asarray(actual.astype(mx.float32))
        cast = np.asarray(expected.astype(mx.bfloat16).astype(mx.float32))
        result["readout_bf16"][key] = dict(dtype=str(actual.dtype),
                vs_fp32=error(observed, expected), vs_once_rounded=error(observed, cast))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        result = worker(args.worker)
    else:
        if args.reference is None:
            parser.error("--reference is required")
        result = {}
        with tempfile.TemporaryDirectory() as tmp:
            for label, source in (("reference", args.reference), ("candidate", args.candidate)):
                out = Path(tmp) / (label + ".json")
                subprocess.run([sys.executable, __file__, "--worker", source, "--out", out],
                               env=dict(os.environ, MLX_ENABLE_TF32="0"), check=True)
                result[label] = json.loads(out.read_text())
        a, b = result["reference"]["readout_bf16"], result["candidate"]["readout_bf16"]
        if a["input_sha256"] != b["input_sha256"] or a["reference"] != b["reference"]:
            raise RuntimeError("unmatched inputs or dense reference")
        print(json.dumps(result, indent=2))
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
