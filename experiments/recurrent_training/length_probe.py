"""Compare pretraining length curricula on exactly the same adjacent token pairs.

Development experiment only. Both arms read the same long windows in order.
They differ in how many of the preceding tokens are visible within each row.
The isolated runner reuses the training recipe of a completed development trial.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from .train import ROOT, evaluate, validation_rows, verify_audit
else:
    from train import ROOT, evaluate, validation_rows, verify_audit


def regroup(raw, length):
    """Split pairs, not tokens. Keep the target at every subwindow boundary."""
    if raw.ndim != 2 or length < 1 or (raw.shape[1] - 1) % length:
        raise ValueError("each sampled sequence must split into complete training rows")
    return raw[:, :-1].reshape(-1, length), raw[:, 1:].reshape(-1, length)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    for key in ("template", "data", "audit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=72)
    p.add_argument("--schedule", type=json.loads,
                   help="Ordered [progress, length] pairs. Defaults to the original curriculum.")
    p.add_argument("--control", type=Path, help="Verify every update against the control run")
    args = p.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from chronos.config_schema import file_sha256
    from chronos.mlx.training.longrun import PhaseSpec, RunSpec, LongRun, PretrainSource
    from chronos.mlx.training.telemetry import code_fingerprint
    from mlx.utils import tree_flatten
    import mlx.core as mx

    folder = args.out.resolve()
    orig = json.loads((args.template / "results.json").read_text())
    spec = json.loads((args.template / "run_spec.json").read_text())
    if orig["split"] != "dev" or spec["init_checkpoint"] or len(spec["phases"]) != 1:
        p.error("expected a development run from scratch")
    phase = PhaseSpec(**spec["phases"][0])
    width = max(w for _, w in phase.seq_len_curriculum)
    if args.schedule is not None:
        phase.seq_len_curriculum = args.schedule
    plan = phase.seq_len_curriculum
    fractions = [f for f, _ in plan]
    if (fractions != sorted(set(fractions)) or fractions[0] != 0 or fractions[-1] >= 1
            or any(type(w) is not int or w < 1 or width % w for _, w in plan)
            or phase.micro_tokens % width or args.steps < 1):
        p.error("invalid schedule or incompatible widths")
    data = args.data.resolve()
    spec.update(phases=[phase], schedule="step", run_dir=str(folder),
                shards_dir=str(data / "shards"), tokenizer_dir=str(data / "tokenizer"))
    audit = json.loads(args.audit.read_text())
    verify_audit(data, audit)
    samples = list(validation_rows(data, phase.seq_len, orig["eval_rows"], "dev"))
    validation = hashlib.sha256(b"".join(t.tobytes() for _, t in samples)).hexdigest()
    if validation != orig["valid_sha256"] or orig["tokenizer_sha256"] != audit["checked"]["tokenizer/tokenizer.json"]:
        raise ValueError("development data or tokenizer changed")
    control = None
    if args.control:
        control = json.loads((args.control / "results.json").read_text())
    conditions = dict(code=code_fingerprint()["sha256"], seed=spec["seed"], steps=args.steps,
                      template_sha256=file_sha256(str(args.template / "run_spec.json")),
                      runner_sha256=file_sha256(__file__), valid_sha256=validation,
                      audit_sha256=file_sha256(str(args.audit)), split="dev", envelope=width,
                      tokenizer_sha256=orig["tokenizer_sha256"])
    if control and any(control[k] != v for k, v in conditions.items()):
        raise ValueError("different implementation, data or training conditions")
    update_hashes, contexts = [], collections.Counter()

    class FixedSource(PretrainSource):
        def batch(self, micro_tokens):
            raw = self.stream.batch(micro_tokens // width, seq_len=width)
            return regroup(raw, self.stream.seq_len)

    class Trial(LongRun):
        def _source(self, _phase):
            return FixedSource(self.spec.shards_dir, width, self.spec.seed)

        def _micro_step(self, grad_fn, ids, labels):
            if not self.pairs_seen:
                self.digest = hashlib.sha256()
            self.digest.update(np.stack((ids, labels), axis=-1).astype("<i4", copy=False).tobytes())
            self.pairs_seen += ids.size
            if self.pairs_seen == phase.tokens_per_step:
                digest = self.digest.hexdigest()
                if control and control["updates"][len(update_hashes)] != digest:
                    raise ValueError("mismatched inputs or targets")
                update_hashes.append(digest)
                contexts[int(ids.shape[1])] += 1
                self.pairs_seen = 0
            return super()._micro_step(grad_fn, ids, labels)

        def _periodic_eval(self, source, phase):
            pass

    folder.mkdir(parents=True, exist_ok=False)
    run = Trial(RunSpec(**spec))
    run.pairs_seen = 0
    run.state["phase_total"] = args.steps
    hasher = hashlib.sha256()
    for name, tensor in sorted(tree_flatten(run.model.parameters())):
        hasher.update(name.encode())
        hasher.update(np.asarray(tensor.astype(mx.float32)).tobytes())
    initial = hasher.hexdigest()
    if initial != orig["initial_sha256"] or (control and control["initial_sha256"] != initial):
        raise ValueError("initial weights changed")
    mx.reset_peak_memory()
    run.run_phase(0, time.monotonic() + 86400)
    if len(update_hashes) != args.steps or run.pairs_seen or run.state.get("rollbacks", 0):
        raise RuntimeError("incomplete schedule experiment")
    peak = mx.get_peak_memory()
    metrics = evaluate(run.model, samples, phase.micro_tokens // phase.seq_len)
    result = dict(**conditions, schedule=plan, weights_sha256=file_sha256(str(folder / "chronos_pretrain.pth")),
                  initial_sha256=initial, train_seconds=run.state["elapsed_s"], peak_mlx_bytes=peak,
                  steps_per_context=contexts, tokens=run.state["tokens_seen"], updates=update_hashes,
                  control_sha256=file_sha256(str(args.control / "results.json")) if control else None,
                  development=metrics)
    with (folder / "results.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("development CE", metrics["ce"], "steps", contexts)


if __name__ == "__main__":
    main()
