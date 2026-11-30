"""Compare BF16 Metal logits from the same checkpoint and the same held-out long record."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from tokenizers import Tokenizer
from chronos.model.config import ChronosConfig
from chronos.model.model_chronos import ChronosForCausalLM
from chronos.mlx.model import ChronosMLXModel
from probe_checkpoint import read_pairs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('spec', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    cfg = ChronosConfig(**spec['model_config'])
    pt = ChronosForCausalLM(cfg).eval()
    pt.load_state_dict(torch.load(args.weights, weights_only=True, map_location='cpu'), strict=True)
    mx.set_default_device(mx.gpu)
    mm = ChronosMLXModel.from_chronos_pytorch(pt, cfg, dtype='bfloat16').eval()
    pt.to('mps', dtype=torch.bfloat16)
    tok = Tokenizer.from_file(str(Path(spec['tokenizer_dir']) / 'tokenizer.json'))
    en, zh = [tok.token_to_id(marker) for marker in ('<|en|>', '<|zh|>')]
    folder = Path(spec['shards_dir']) / 'long_context/pt/valid/long'
    source, target = read_pairs(folder, en, zh, 1)[0]
    ids = np.array([[en, *source, zh, *target[:-1]]], dtype=np.int32)
    x = torch.tensor(ids, device='mps', dtype=torch.long)
    n = len(target)
    torch_logits = pt(x, logits_to_keep=n, logits_dtype=torch.float32).logits.cpu()[0]
    hidden, _, _ = mm(mx.array(ids), return_hidden=True)
    head = mm.embed_tokens.weight if cfg.tie_word_embeddings else mm.lm_head.weight
    mlx_logits = torch.from_numpy(np.array(hidden[0, -n:].astype(mx.float32) @ head.astype(mx.float32).T))
    labels = torch.from_numpy(np.array(target, dtype=np.int64))
    f = torch.nn.functional
    result = dict(record=0, source_tokens=len(source), positions=n, torch_device='mps', mlx_device='gpu',
                  precision='bfloat16 trunk, float32 LM head', torch_ce=f.cross_entropy(torch_logits, labels).item(),
                  mlx_ce=f.cross_entropy(mlx_logits, labels).item(),
                  mean_cosine=f.cosine_similarity(torch_logits, mlx_logits, dim=-1).mean().item(),
                  agreeing_greedy=int((torch_logits.argmax(-1) == mlx_logits.argmax(-1)).sum()))
    print(result)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
