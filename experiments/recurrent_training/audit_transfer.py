"""Screen assistant and translation test records against the local training package.

The result contains checksums, counts and exclusion indices, no corpus text.
Run before opening model outputs. All offsets are in the tokenized stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .audit_data import exact_matches
    from .train import ROOT
else:
    from audit_data import exact_matches
    from train import ROOT


def files(data):
    for name in sorted((data / "shards/sft").glob("*/*")):
        if name.is_file() and name.suffix in {".bin", ".idx", ".lmask", ".plen"}:
            yield name
    yield from sorted((data / "shards/pretrain/train").glob("*.bin"))
    yield from sorted(data.glob("raw/**/devtest-*.parquet"))
    yield data / "tokenizer/tokenizer.json"
    yield data / "shards/pretrain_manifest.json"


def verify(data, expected):
    from chronos.config_schema import file_sha256
    checked = {}
    for path in files(data):
        rel = path.relative_to(data).as_posix()
        checksum = file_sha256(str(path))
        if not checksum or checksum != expected.get(rel):
            raise ValueError(f"missing or changed data: {rel}")
        checked[rel] = checksum
    return checked


def sft_records(folder, dtype):
    """Yield raw tokens, dense response mask and a stable per-record index."""
    for stem in sorted(folder.glob("*.plen")):
        ids = np.memmap(stem.with_suffix(".bin"), dtype=dtype, mode="r")
        offsets = np.fromfile(stem.with_suffix(".idx"), dtype=np.int64)
        plens = np.fromfile(stem, dtype=np.int32)
        mask = np.memmap(stem.with_suffix(".lmask"), dtype=np.uint8, mode="r")
        if (len(ids) != len(mask) or len(offsets) != len(plens) + 1
                or offsets[0] != 0 or offsets[-1] != len(ids) or np.any(np.diff(offsets) <= plens)
                or np.any(plens <= 0) or mask.max() > 1):
            raise ValueError(f"invalid SFT shard {stem.name}")
        for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
            live = mask[start:end]
            if not live[plens[i]] or live[:plens[i]].any():
                raise ValueError(f"prompt boundary differs from the mask in {stem.name} row {i}")
            yield ids[start:end], live, (stem.stem, i)


def translation_records(data, dtype):
    """Use the same user message and assistant prefix as the packaged English-Chinese task."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(data / "tokenizer/tokenizer.json"))
    paths = sorted(data.glob("raw/**/eng_Latn-zho_Hans/devtest-*.parquet"))
    if not paths or tok.get_vocab_size() > 1 + np.iinfo(dtype).max:
        raise ValueError("missing bilingual devtest or incompatible tokenizer")
    pairs = pq.read_table(paths, columns=["sentence_eng_Latn", "sentence_zho_Hans"]).to_pylist()
    for i, pair in enumerate(pairs):
        en, zh = pair["sentence_eng_Latn"], pair["sentence_zho_Hans"]
        prompt = f"<|im_start|>user\n翻译成中文，只输出译文：\n{en}<|im_end|>\n<|im_start|>assistant\n"
        x = tok.encode(prompt, add_special_tokens=False).ids
        y = tok.encode(zh, add_special_tokens=False).ids
        ids = np.asarray(x + y, dtype=dtype)
        mask = np.arange(len(ids)) >= len(x)
        yield ids, mask, (i, en, zh)


def audit(data, span):
    sums = {name: digest for digest, name in (line.split(maxsplit=1)
            for line in (data / "SHA256SUMS").read_text().splitlines())}
    checked = verify(data, sums)
    dtype = np.dtype(json.loads((data / "shards/pretrain_manifest.json").read_text())["dtype"])
    folder = data / "shards/sft"
    train_count = train_tokens = train_labels = 0
    hashes = set()
    for ids, mask, _ in sft_records(folder / "train", dtype):
        train_count += 1
        train_tokens += len(ids)
        train_labels += int(mask.sum())
        hashes.add(hashlib.sha256(ids).digest())
    print("train", train_count, train_tokens, train_labels, flush=True)
    rows, forbidden, tags = [], set(), []
    summary = {}
    for section, iterator in (("sft", sft_records(folder / "valid", dtype)),
                              ("flores", translation_records(data, dtype))):
        tokens = labels = repeated = short = 0
        unique = set()
        start = len(rows)
        for i, (ids, mask, _) in enumerate(iterator):
            digest = hashlib.sha256(ids).digest()
            if digest in hashes or digest in unique:
                forbidden.add(len(rows))
                repeated += 1
            unique.add(digest)
            rows.append(np.asarray(ids, dtype=dtype).copy())
            tags.append((section, i))
            short += int(len(ids) < span)
            tokens += len(ids)
            labels += int(mask.sum())
        summary[section] = dict(records=len(rows)-start, tokens=tokens, targets=labels,
                                shorter_than_span=short, duplicated_records=repeated, exclude=[])
    inputs = sorted((data / "shards/pretrain/train").glob("*.bin")) + sorted((folder / "train").glob("*.bin"))
    if not train_count or not inputs or not all(d["records"] for d in summary.values()):
        raise ValueError("incomplete training or evaluation package")
    overlap = set(exact_matches(rows, inputs, dtype, span))
    for index in sorted(overlap | forbidden):
        section, row = tags[index]
        summary[section]["exclude"].append(row)
    for name, s in summary.items():
        print(name, s["records"], "excluded", len(s["exclude"]), flush=True)
    return dict(checked=checked, dtype=dtype.name, sft_train=dict(records=train_count, tokens=train_tokens,
                targets=train_labels), span=span, tests=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--span", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    report = audit(args.data, args.span)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
