"""下流 LM 試験: トークナイザーごとに同じ小さな GRU を学習し、検証データの BPB（1バイトあたりのビット数）を比べる。

BPB はトークンの数え方に依存しない（総ビット / 総 UTF-8 バイト）ので、細かさの違うトークナイザーを公平に比べられる。
語彙は compare.py と同じ作り方で、青空 slice 0（30万字）から作る。LM の学習データは同じ本文（--lm-chars 字）を
同じ回数（--epochs）だけ読む＝「同じ文章量」で比べる。ステップ数はトークン数に応じて変わる（ログに残す）。
"""
import argparse, hashlib, json, math, os, random, time, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import load_docs, ngram_surprisal, score_from_signal, match_std, to_rank
from frogtok import FrogTok
from frogtok._sparse import graph
from frogtok._features import features as frog_features


def build_tokenizers(train, vocab, conds):
    """条件名 fam:transform:weight[:end]。end=one（FrogTok どおり末尾=1）/ skip（末尾の出現を数えない）。"""
    from frogtok._engine import deltas
    ids, dst, w, *_ = graph(train)
    cache = {}
    def feats(end):
        if end not in cache:
            if end == 'one':
                fB = frog_features(train, ids, dst, w, 'none', 8)
            else:
                fB = score_from_signal(train, [deltas(t, ids, w, dst, w, 'none') for t in train], 8, end='skip')
            fC_raw = score_from_signal(train, ngram_surprisal(train, 2), 8, end=end)
            cache[end] = {'std': (fB, match_std(fC_raw, fB)), 'rank': (to_rank(fB), to_rank(fC_raw))}
        return cache[end]
    out = {}
    for name in conds:
        parts = name.split(':')
        fam, tr, wt = parts[:3]; end = parts[3] if len(parts) > 3 else 'one'
        wt = float(wt)
        if fam == 'A':
            feat, wt = {}, 0.0
        else:
            b, c = feats(end)[tr]
            if fam == 'B': feat = b
            elif fam == 'C': feat = c
            else:
                keys = list(b); vals = [b[k] for k in keys]; random.Random(0).shuffle(vals); feat = dict(zip(keys, vals))
        out[name] = FrogTok(vocab, wt, feature_provider=(lambda ds, f=feat: f), max_len=8).fit(train)
    return out


def encode_stream(tok, docs):
    nl = tok.encode('\n')
    ids = []
    for d in docs:
        ids.extend(tok.encode(d)); ids.extend(nl)
    nbytes = sum(len(d.encode('utf-8')) + 1 for d in docs)
    return np.array(ids, dtype=np.int64), nbytes


class GRULM(nn.Module):
    def __init__(self, V, d=256, h=512):
        super().__init__()
        self.emb = nn.Embedding(V, d); self.rnn = nn.GRU(d, h, batch_first=True)
        self.proj = nn.Linear(h, d); self.head = nn.Linear(d, V)

    def forward(self, x, state=None):
        y, state = self.rnn(self.emb(x), state)
        return self.head(self.proj(y)), state


def predicted_bytes(tok, ids, streams=16):
    """evaluate() が実際に予測するトークン（ids[1 : n*streams+1]）の UTF-8 バイト数の合計。"""
    n = (len(ids) - 1) // streams
    lens = np.array([len(tok.token_bytes(i)) for i in range(tok.vocab_size)], dtype=np.int64)
    return int(lens[ids[1:n * streams + 1]].sum())


def evaluate(model, ids, target_bytes, streams=16, seq=256):
    """総ビット数 / 実際に予測したトークンのバイト数（target_bytes = predicted_bytes(...)）。"""
    model.eval()
    n = (len(ids) - 1) // streams
    x = torch.from_numpy(ids[:n * streams].reshape(streams, n))
    y = torch.from_numpy(ids[1:n * streams + 1].reshape(streams, n))
    total, state = 0.0, None
    with torch.no_grad():
        for s in range(0, n, seq):
            logits, state = model(x[:, s:s + seq], state)
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, s:s + seq].reshape(-1), reduction='sum').item()
    return total / math.log(2) / target_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conds', default='A:none:0,B:std:1,B:rank:5,C:rank:5,D:rank:5')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--vocab', type=int, default=8192)
    ap.add_argument('--lm-chars', type=int, default=1_000_000)
    ap.add_argument('--valid-chars', type=int, default=100_000)
    ap.add_argument('--epochs', type=float, default=4)
    ap.add_argument('--seq', type=int, default=128)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--out', default='results/bpb_aozora.json')
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    tok_train = load_docs('aozora', 'train', 0, 300_000)
    lm_train = load_docs('aozora', 'train', 0, a.lm_chars)
    valid = load_docs('aozora', 'valid', 0, a.valid_chars)
    conds = a.conds.split(',')
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 再開時は、結果に影響する設定と教材がすべて同じときだけ続きから足す
    digest = lambda docs: hashlib.sha256('\n'.join(docs).encode('utf-8')).hexdigest()
    import frogtok
    config = {'format': 2, 'vocab': a.vocab, 'lm_chars': a.lm_chars, 'valid_chars': a.valid_chars,
              'epochs': a.epochs, 'seq': a.seq, 'batch': a.batch, 'model': 'GRU d256 h512, AdamW 2e-3 OneCycle',
              'tok_train_sha256': digest(tok_train), 'lm_train_sha256': digest(lm_train), 'valid_sha256': digest(valid),
              'frogtok_version': frogtok.__version__,
              'bpb_py_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if out_path.exists():
        saved = json.loads(out_path.read_text())
        if saved.get('config') != config:
            raise SystemExit(f'{out_path} was written with different settings; use another --out')
        results = saved['runs']
    else:
        results = {}

    t0 = time.time(); toks = build_tokenizers(tok_train, a.vocab, conds)
    print(f'tokenizers {time.time()-t0:.0f}s', flush=True)
    for name in conds:
        tok = toks[name]
        tr, _ = encode_stream(tok, lm_train); va, vb = encode_stream(tok, valid)
        tb = predicted_bytes(tok, va)
        V = tok.vocab_size
        steps = int(a.epochs * len(tr) / (a.seq * a.batch))
        for seed in [int(s) for s in a.seeds.split(',')]:
            key = f'{name}|{seed}'
            if key in results:
                continue
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            model = GRULM(V); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.05)
            t0 = time.time(); model.train()
            for step in range(steps):
                st = rng.integers(0, len(tr) - a.seq - 1, a.batch)
                xb = torch.from_numpy(np.stack([tr[s:s + a.seq] for s in st]))
                yb = torch.from_numpy(np.stack([tr[s + 1:s + a.seq + 1] for s in st]))
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            bpb = evaluate(model, va, tb)
            results[key] = {'cond': name, 'seed': seed, 'bpb': bpb, 'steps': steps, 'train_tokens': int(len(tr)),
                            'valid_tokens': int(len(va)), 'valid_bytes': vb, 'predicted_bytes': tb, 'chars_per_token_valid': sum(map(len, valid)) / len(va),
                            'vocab_size': V, 'seconds': time.time() - t0}
            print(f'{key} bpb={bpb:.4f} steps={steps} {time.time()-t0:.0f}s', flush=True)
            out_path.write_text(json.dumps({'config': config, 'runs': results}, ensure_ascii=False, indent=1))
    print('done')


if __name__ == '__main__':
    main()
