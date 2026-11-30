"""FrogTok 境界センサー比較実験。

同じ教材・同じ語彙数で、語彙形成の「境界の手がかり」だけを差し替えて比べる。
  A  activation_weight=0（手がかりなし、BPE寄り）
  B  🐸活性（FrogTok 標準の疎グラフ）
  C  文字 n-gram surprisal（比較用の単純な手がかり。B と標準偏差をそろえる）
  D  B の値を部分文字列間でシャッフル（「何か揺らせば効く」かの対照）

評価は検証データで:
  chars/token（dp / frequency）、janome 形態素境界に対するトークン境界の P/R/F1、
  形態素境界をまたぐトークンの割合。
"""
import argparse, json, math, os, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
from frogtok import FrogTok
from frogtok._sparse import graph
from frogtok._features import features as frog_features

# 教材の場所。tiny-lm-growth の data/ を指す（取得方法は experiments/README.md）。
DATA = Path(os.environ.get('FROGTOK_DATA', 'data'))


def load_docs(corpus, split, slice_idx, n_chars):
    path = DATA / ('aozora' if corpus == 'aozora' else '') / f'{split}.txt'
    docs = [l for l in path.read_text(encoding='utf-8').split('\n') if l.strip()]
    if n_chars is None:
        return docs
    # 先頭から slice_idx 番目の n_chars 文字ぶん（文書単位、互いに重ならない）
    out, total, k = [], 0, 0
    for d in docs:
        if k == slice_idx:
            out.append(d)
        total += len(d)
        if total >= n_chars:
            if k == slice_idx:
                break
            k += 1
            total = 0
    if not out:
        raise SystemExit(f'slice {slice_idx} is out of range')
    return out


def ngram_surprisal(docs, order, alpha=0.1):
    """各文字の -log2 p(c_i | 直前 order-1 文字)。add-alpha 平滑化、教材内で推定（B と同条件）。"""
    ctx_counts, pair_counts = Counter(), Counter()
    chars = set()
    for t in docs:
        s = '\x02' * (order - 1) + t
        chars.update(t)
        for i in range(order - 1, len(s)):
            c = s[i - order + 1:i]
            ctx_counts[c] += 1
            pair_counts[c, s[i]] += 1
    V = len(chars) + 1
    out = []
    for t in docs:
        s = '\x02' * (order - 1) + t
        r = [-math.log2((pair_counts[s[i - order + 1:i], s[i]] + alpha) / (ctx_counts[s[i - order + 1:i]] + alpha * V))
             for i in range(order - 1, len(s))]
        out.append(np.array(r))
    return out


def score_from_signal(docs, signals, max_len, end='one'):
    """FrogTok と同じ式: 両端の驚きの平均 − 内側の驚きの平均。
    end='one': FrogTok どおり、文書末尾では右端=1（固定の最大値）。
    end='skip': 文書末尾での出現は右端の情報がないので数えない（末尾にしか出ない候補は点数なし＝中立）。"""
    sums, counts = Counter(), Counter()
    for t, a in zip(docs, signals):
        r = a / (1 + a)
        for i in range(len(t)):
            for j in range(i + 2, min(len(t), i + max_len) + 1):
                if j == len(t) and end == 'skip':
                    continue
                p = t[i:j]
                sums[p] += (r[i] + (r[j] if j < len(t) else 1)) / 2 - r[i + 1:j].mean()
                counts[p] += 1
    return {p: sums[p] / counts[p] for p in counts}


def match_std(feat, ref):
    """exp(w*feat) の並びは定数シフトに不変なので、尺度（標準偏差）だけ B にそろえる。"""
    a = np.array(list(feat.values())); b = np.array(list(ref.values()))
    k = b.std() / a.std() if a.std() > 0 else 0.0
    m = a.mean()
    return {p: (v - m) * k for p, v in feat.items()}


def to_rank(feat):
    """順位に直して [-0.5, 0.5] に一様に並べる（外れ値の影響を消す）。同点は同じ値。"""
    vals = sorted(set(feat.values()))
    if len(vals) < 2:
        return {p: 0.0 for p in feat}
    pos = {v: i / (len(vals) - 1) - 0.5 for i, v in enumerate(vals)}
    return {p: pos[v] for p, v in feat.items()}


def boundaries_from_ids(tok, text, ids):
    char_ends = set(); off = 0
    for ch in text:
        off += len(ch.encode('utf-8')); char_ends.add(off)
    byte2char = {}; off = 0
    for ci, ch in enumerate(text):
        off += len(ch.encode('utf-8')); byte2char[off] = ci + 1
    out = set(); off = 0
    for i in ids:
        off += len(tok.token_bytes(i))
        if off in byte2char:
            out.add(byte2char[off])
    out.discard(len(text))
    return out


def evaluate(tok, docs, morph):
    res = {}
    n_chars = sum(len(t) for t in docs)
    for mode in ('dp', 'frequency'):
        tp = fp = fn = toks = cross = 0
        for t, mb in zip(docs, morph):
            ids = tok.encode(t, mode=mode)
            assert tok.decode(ids) == t
            toks += len(ids)
            if mb is None:
                continue
            tb = boundaries_from_ids(tok, t, ids)
            tp += len(tb & mb); fp += len(tb - mb); fn += len(mb - tb)
            # 形態素境界をまたぐトークン: 前後のトークン境界の間に形態素境界がある
            cuts = sorted(tb | {0, len(t)})
            mb_sorted = sorted(mb)
            import bisect
            for s, e in zip(cuts, cuts[1:]):
                lo = bisect.bisect_right(mb_sorted, s); hi = bisect.bisect_left(mb_sorted, e)
                if hi > lo:
                    cross += 1
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
        res[mode] = {'chars_per_token': n_chars / toks, 'P': P, 'R': R,
                     'F1': 2 * P * R / (P + R) if P + R else 0, 'cross_rate': cross / toks}
    return res


def morph_boundaries(docs):
    from janome.tokenizer import Tokenizer
    jt = Tokenizer()
    out, skipped = [], 0
    for t in docs:
        surf = [x.surface for x in jt.tokenize(t)]
        if ''.join(surf) != t:
            out.append(None); skipped += 1; continue
        b, off = set(), 0
        for s in surf[:-1]:
            off += len(s); b.add(off)
        out.append(b)
    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', choices=['zenn', 'aozora'], required=True)
    ap.add_argument('--slice', type=int, default=0)
    ap.add_argument('--train-chars', type=int, default=None)
    ap.add_argument('--valid-chars', type=int, default=None)
    ap.add_argument('--vocab', type=int, required=True)
    ap.add_argument('--order', type=int, default=2)
    ap.add_argument('--weights', default='1')
    ap.add_argument('--transform', choices=['std', 'rank'], default='std')
    ap.add_argument('--end', choices=['one', 'skip'], default='one')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    train = load_docs(a.corpus, 'train', a.slice, a.train_chars)
    valid = load_docs(a.corpus, 'valid', 0, a.valid_chars)
    meta = {'corpus': a.corpus, 'slice': a.slice, 'vocab': a.vocab, 'order': a.order,
            'train_chars': sum(map(len, train)), 'train_docs': len(train),
            'valid_chars': sum(map(len, valid)), 'valid_docs': len(valid)}
    print(json.dumps(meta, ensure_ascii=False), flush=True)

    t0 = time.time(); morph, skipped = morph_boundaries(valid)
    meta['morph_skipped_docs'] = skipped; print(f'janome {time.time()-t0:.0f}s skipped={skipped}', flush=True)

    max_len = 8
    t0 = time.time()
    ids, dst, w, *_ = graph(train)
    if a.end == 'one':
        fB = frog_features(train, ids, dst, w, 'none', max_len)
    else:
        from frogtok._engine import deltas
        fB = score_from_signal(train, [deltas(t, ids, w, dst, w, 'none') for t in train], max_len, end='skip')
    meta['end'] = a.end
    print(f'frog features {time.time()-t0:.0f}s n={len(fB)}', flush=True)
    t0 = time.time()
    fC_raw = score_from_signal(train, ngram_surprisal(train, a.order), max_len, end=a.end)
    fC = match_std(fC_raw, fB)
    print(f'ngram features {time.time()-t0:.0f}s', flush=True)
    if a.transform == 'rank':
        fB = to_rank(fB); fC = to_rank(fC_raw)
    meta['transform'] = a.transform
    keys = list(fB); vals = [fB[k] for k in keys]; random.Random(0).shuffle(vals)
    fD = dict(zip(keys, vals))
    corr = float(np.corrcoef([fB[k] for k in keys], [fC_raw[k] for k in keys])[0, 1])
    meta['corr_B_C_features'] = corr
    print(f'corr(B,C)={corr:.3f}', flush=True)

    conds = {'A_none': (0.0, {})}
    for wt in [float(x) for x in a.weights.split(',')]:
        sfx = '' if wt == 1 else f'_w{wt:g}'
        conds.update({'B_frog' + sfx: (wt, fB), 'C_ngram' + sfx: (wt, fC), 'D_shuffled' + sfx: (wt, fD)})
    results = {}
    for name, (wgt, feat) in conds.items():
        t0 = time.time()
        tok = FrogTok(a.vocab, wgt, feature_provider=(lambda ds, f=feat: f), max_len=max_len)
        tok.fit(train).fit_frequency(train)
        r = evaluate(tok, valid, morph)
        r['vocab_size'] = tok.vocab_size
        vB = set(tok.vocab)
        r['vocab'] = sorted(vB)
        results[name] = r
        print(f"{name} {time.time()-t0:.0f}s dp c/t={r['dp']['chars_per_token']:.3f} P={r['dp']['P']:.3f} R={r['dp']['R']:.3f} F1={r['dp']['F1']:.3f} cross={r['dp']['cross_rate']:.3f}", flush=True)

    # 語彙の重なり（B と各条件）
    base = set(results['B_frog']['vocab'])
    for name, r in results.items():
        r['jaccard_vs_B'] = len(base & set(r['vocab'])) / len(base | set(r['vocab']))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'meta': meta, 'results': results}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('saved', a.out)


if __name__ == '__main__':
    main()
