"""Paired Chronos MLX GPU training on retrieval from packed documents."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


def make_data(path, step_count):
    rng = np.random.default_rng(317)
    keys = tuple(range(4, 12))
    values = tuple(range(12, 20))
    query = 2
    sep = 0

    def rows(documents):
        tokens, answers = [], []
        for key_list, val_list, query_index in documents:
            decoys = rng.choice([v for v in values if v != val_list[query_index]],
                                size=len(key_list), replace=False)
            order = rng.permutation(len(key_list))
            a = [tok for i in order for tok in (key_list[i], int(decoys[i]))]
            b = [tok for pair in zip(key_list, val_list) for tok in pair]
            ask_key = key_list[query_index]
            tokens.append(a + [sep] + b + [query, ask_key])
            answers.append(val_list[query_index])
        ids = np.array(tokens, dtype=np.int32)
        labels = np.full_like(ids, -100)
        labels[:, -1] = answers
        return ids, labels

    # Enumerating B guarantees that train/held-out have disjoint document B
    # even if their distractor document A differs. Individual tokens recur.
    all_b = list(itertools.product(itertools.permutations(keys, 2),
                                   itertools.permutations(values, 2), range(2)))
    rng.shuffle(all_b)
    train = rows(all_b[:3072])
    heldout = rows(all_b[3072:4096])
    longer_b = set()
    while len(longer_b) < 1024:
        k = tuple(map(int, rng.choice(keys, 3, replace=False)))
        v = tuple(map(int, rng.choice(values, 3, replace=False)))
        longer_b.add((k, v, int(rng.integers(3))))
    longer = rows(sorted(longer_b))
    steps = rng.integers(len(train[0]), size=(step_count, 24), dtype=np.int32)

    def doc_b(x):
        return {tuple(row[row.shape[0] // 2:]) for row in x}

    assert not (doc_b(train[0]) & doc_b(heldout[0]))
    np.savez_compressed(path, train_ids=train[0], train_labels=train[1],
                       heldout_ids=heldout[0], heldout_labels=heldout[1],
                       longer_ids=longer[0], longer_labels=longer[1], batch_indices=steps)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path.insert(0, str(args.source.resolve()))
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    import chronos
    from chronos.model.config import ChronosConfig
    from chronos.mlx.model import ChronosMLXModel
    from chronos.mlx.training.trainer import lm_ce
    from chronos.expert_clusters import segment_ids_mx

    assert chronos.__version__ == args.version, chronos.__file__
    mx.set_default_device(mx.gpu)
    mx.random.seed(args.seed)
    data = np.load(args.output / "data.npz")
    options = dict(architecture_version=3, hidden_size=64, intermediate_size=128,
                   num_hidden_layers=3, prelude_layers=1, coda_layers=1,
                   vocab_size=24, num_attention_heads=4, num_key_value_heads=2,
                   kv_latent_dim=16, rope_dim=8, rope_layout="per_head",
                   max_position_embeddings=64, sliding_window_size=32,
                   recurrent_depth=3, min_recurrent_depth=3, adaptive_halting=False,
                   recurrent_attention_mode="shared_first", recurrent_order="block",
                   use_moe=False, dropout=0.0, fallback_mask_prob=0.0,
                   document_masking=True, activation_checkpointing=args.recompute == "block",
                   recompute_scope="block", recompute_policy="all", attention_block_size=0,
                   ce_chunk_size=0)
    cfg = ChronosConfig(**options)
    model = ChronosMLXModel(cfg).train()
    state_file = args.output / "initial.safetensors"
    if state_file.exists():
        model.load_weights(str(state_file), strict=True)
    else:
        mx.eval(model.parameters())
        model.save_weights(str(state_file))
    mx.eval(model.parameters())
    if args.init_only:
        return
    opt = optim.AdamW(learning_rate=0.002, weight_decay=0.01)

    def loss(m, x, y):
        ce, _, _ = lm_ce(m, x, y, aligned=True)
        return ce

    grad = nn.value_and_grad(model, loss)
    ids, labs = data["train_ids"], data["train_labels"]
    schedule = data["batch_indices"][:args.steps]
    if len(schedule) != args.steps:
        raise ValueError("The dataset does not contain enough scheduled batches")
    bx, by = mx.array(ids[schedule]), mx.array(labs[schedule])
    mx.eval(bx, by)

    def gradient_probe():
        values, trees = [], []
        try:
            for enabled in (False, True):
                cfg.activation_checkpointing = enabled
                value, tree = grad(model, bx[0], by[0])
                mx.eval(value, tree)
                values.append(value.item())
                trees.append(dict(tree_flatten(tree)))
        finally:
            cfg.activation_checkpointing = options["activation_checkpointing"]
        baseline, replay = trees
        names = sorted(baseline)
        a = mx.concatenate([baseline[name].reshape(-1) for name in names])
        b = mx.concatenate([replay[name].reshape(-1) for name in names])
        similarity = (mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()
        diff = (mx.linalg.norm(a - b) / mx.linalg.norm(a)).item()
        return dict(loss_uncheckpointed=values[0], loss_checkpointed=values[1],
                    relative_gradient_l2=diff, gradient_cosine=similarity)

    def evaluate(x, y):
        ce_sum = 0.0
        guesses = []
        for i in range(0, len(x), 128):
            tokens = mx.array(x[i:i + 128])
            target = mx.array(y[i:i + 128, -1])
            logits, _, _ = model(tokens, segments=segment_ids_mx(tokens), logits_dtype=mx.float32)
            logits = logits[:, -1, :]
            ce = mx.sum(nn.losses.cross_entropy(logits, target))
            predictions = mx.argmax(logits, axis=-1)
            mx.eval(ce, predictions)
            ce_sum += ce.item()
            guesses.extend(predictions.tolist())
        correct = int(np.sum(np.asarray(guesses) == y[:, -1]))
        return dict(ce=ce_sum / len(x), correct=correct, n=len(x), accuracy=correct / len(x)), guesses

    run_name = "v" + args.version + ("-control" if args.recompute == "off" else "")
    metrics_file = args.output / (run_name + ".json")
    log = dict(version=args.version, source=str(args.source), device=mx.device_info()["device_name"],
               mlx=mx.__version__, precision="float32", initialization_seed=args.seed,
               parameters=sum(p.size for _, p in tree_flatten(model.parameters())),
               initial_weights_sha256=digest(state_file), dataset_sha256=digest(args.output / "data.npz"),
               config=options, updates=args.steps, optimizer=dict(name="AdamW", lr=0.002, weight_decay=0.01),
               batch_size=int(schedule.shape[1]), gradient_probe=gradient_probe(), history=[])
    print(run_name, log["device"], log["parameters"], log["gradient_probe"], flush=True)
    train_probe = slice(0, 512)
    sets = {"train_probe": (ids[train_probe], labs[train_probe]),
            "heldout": (data["heldout_ids"], data["heldout_labels"]),
            "longer": (data["longer_ids"], data["longer_labels"])}
    x_heldout, y_heldout = sets["heldout"]
    query_groups = defaultdict(list)
    for i, row in enumerate(x_heldout):
        sep = int(np.flatnonzero(row == 0).item())
        query_groups[tuple(row[sep + 1:-2])].append(i)
    query_pairs = np.array([g for g in query_groups.values() if len(g) == 2])
    if len(query_pairs) == 0:
        raise ValueError("The held-out set needs matched queries")
    assert np.all(x_heldout[query_pairs[:, 0], -1] != x_heldout[query_pairs[:, 1], -1])
    assert np.all(y_heldout[query_pairs[:, 0], -1] != y_heldout[query_pairs[:, 1], -1])
    update_seconds = 0.0

    def record(step, recent):
        model.eval()
        entry = dict(step=step, train_ce_recent=float(np.mean(recent)) if recent else None,
                     optimizer_seconds=update_seconds)
        try:
            for name, (x, y) in sets.items():
                entry[name], predictions = evaluate(x, y)
                if name == "heldout":
                    right_doc_values = x_heldout[:, 6:-2:2]
                    predictions_array = np.asarray(predictions)
                    from_right_doc = (predictions_array[:, None] == right_doc_values).any(axis=1)
                    matched = predictions_array[query_pairs]
                    paired_truth = y_heldout[query_pairs, -1]
                    entry["heldout"].update(
                        right_document_predictions=int(from_right_doc.sum()),
                        paired_queries_n=len(query_pairs),
                        paired_queries_both_correct=int((matched == paired_truth).all(axis=1).sum()),
                        paired_queries_prediction_changed=int((matched[:, 0] != matched[:, 1]).sum()),
                    )
                if step == args.steps:
                    log.setdefault("final_predictions", {})[name] = predictions
        finally:
            model.train()
        log["history"].append(entry)
        tmp = metrics_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(log, indent=2) + "\n")
        tmp.replace(metrics_file)
        print(run_name, json.dumps(entry, separators=(",", ":")), flush=True)

    record(0, [])
    recent = []
    for index in range(args.steps):
        start = time.perf_counter()
        value, grads = grad(model, bx[index], by[index])
        opt.update(model, grads)
        mx.eval(value, model.parameters(), opt.state)
        update_seconds += time.perf_counter() - start
        scalar = value.item()
        if not math.isfinite(scalar):
            raise ValueError(f"Invalid loss at update {index + 1}: {scalar}")
        recent.append(scalar)
        step = index + 1
        milestones = (50, 100, 200, 400, 600, 800, 1500)
        if step in milestones or step % 1000 == 0 or step == args.steps:
            record(step, recent)
            recent.clear()
    model.save_weights(str(args.output / (run_name + "-final.safetensors")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--source", type=Path)
    p.add_argument("--version", choices=("0.3.5", "0.3.6"))
    p.add_argument("--recompute", choices=("block", "off"), default="block")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=615)
    p.add_argument("--init-only", action="store_true")
    p.add_argument("--make-data", action="store_true")
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    if args.make_data:
        make_data(args.output / "data.npz", args.steps)
    else:
        if args.source is None or args.version is None:
            p.error("--source and --version are required when training")
        run(args)


if __name__ == "__main__":
    main()
