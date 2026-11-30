"""Paired source swaps on serialized EN -> ZH validation documents of the expanded PT run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM


def read_pairs(folder, en, zh, limit):
    meta = json.loads((folder / "index.json").read_text())
    dtype = np.dtype([tuple(field) for field in meta["record_dtype"]])
    pairs = []
    for part in meta["parts"]:
        stem = folder / part["stem"]
        ids = np.memmap(stem.with_suffix(".bin"), mode="r", dtype="<u2")
        for r in np.fromfile(stem.with_suffix(".rec"), dtype=dtype):
            record = ids[r["offset"]:r["offset"] + r["length"]]
            pos = np.flatnonzero(record == zh)
            if len(pos) != 1 or record[0] != en:
                continue
            source, targets = record[1:pos[0]], record[pos[0]+1:-1][:64]
            if len(source) and len(targets):
                pairs.append((source, targets))
            if len(pairs) == limit:
                return pairs
    return pairs


@torch.inference_mode()
def score(model, source, targets, en, zh, depth):
    # Chunk only prefill. Preserve absolute positions and the recurrent KV layout.
    prefix = torch.tensor([en, *source], dtype=torch.long)[None]
    cache = None
    for chunk in prefix.split(256, dim=1):
        cache = model(chunk, past_key_values=cache, use_cache=True, recurrent_depth=depth,
                      logits_to_keep=1).past_key_values
    y = torch.tensor(targets.astype(np.int64))
    queries = torch.cat([torch.tensor([zh]), y[:-1]])[None]
    logits = model(queries, past_key_values=cache, recurrent_depth=depth).logits[0]
    return float(F.cross_entropy(logits, y, reduction="sum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    spec = json.loads(args.spec.read_text())
    data = Path(spec["shards_dir"])
    tok = Tokenizer.from_file(str(Path(spec["tokenizer_dir"]) / "tokenizer.json"))
    en, zh = (tok.token_to_id(t) for t in ("<|en|>", "<|zh|>"))
    cfg = ChronosConfig(**spec["model_config"])
    model = ChronosForCausalLM(cfg).eval()
    with args.weights.open("rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
        f.seek(0)
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True), strict=True)
    rows = []
    for bucket, limit in (("short", 24), ("medium", 6), ("long", 4)):
        folder = data / ("pt/validation" if bucket == "short" else "long_context/pt/valid") / bucket
        pairs = read_pairs(folder, en, zh, limit)
        for i, (src, targets) in enumerate(pairs):
            donor = pairs[(i + 1) % len(pairs)][0]
            replace = min(len(src), len(donor)) - (0 if bucket == "short" else 128)
            swapped = np.concatenate([donor[:replace], src[replace:]])
            for depth in (1, cfg.recurrent_depth):
                nll = score(model, src, targets, en, zh, depth)
                wrong = score(model, swapped, targets, en, zh, depth)
                rows.append(dict(bucket=bucket, record=i, depth=depth, source_length=len(src),
                                 replaced=replace, labels=len(targets), nll=nll, swapped_nll=wrong))
        print(bucket, "done", flush=True)
        args.output.write_text(json.dumps(dict(checkpoint_sha256=digest, torch=torch.__version__,
                                              device="cpu", rows=rows), indent=2))


if __name__ == "__main__":
    main()
