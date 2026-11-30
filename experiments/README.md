# Experiment: does frog activation help build a vocabulary?

[日本語](README.ja.md)

FrogTok builds its vocabulary like BPE, by repeatedly merging the most frequent adjacent pair, but reorders merges
by `count × exp(weight × score)`. The score comes from reading text with a CSE-Frog-style activation graph: a
candidate scores high when activation changes sharply at both ends and little inside. These experiments test
whether that score is useful.

## Conditions

Same corpus and vocabulary budget; only the score changes.

| Condition | Score |
|---|---|
| A | none (weight 0, close to BPE) |
| B | frog activation (FrogTok) |
| C | character-bigram surprisal (a simple baseline) |
| D | B's values shuffled across candidates (control) |

Weights 1, 5 and 20. Two score scalings: `std` (C rescaled to B's standard deviation) and `rank` (scores replaced
by ranks to remove outliers).

## Measurements

1. **Morpheme-boundary F1** (`compare.py`): token boundaries against janome morpheme boundaries. Shorter tokens raise
   F1 by themselves, so conditions are **compared at equal characters per token** by interpolation (`analyze.py`).
2. **Downstream BPB** (`bpb.py`): the same small GRU is trained on each tokenization and evaluated in bits per byte
   on held-out text. Every condition reads the same amount of text.

## Results (Aozora Bunko)

- Boundary F1: vocabularies built from three disjoint 300,000-character training slices (`--slice 0,1,2`), all
  evaluated on the same validation text (the first 100,000 characters of the validation split).
- BPB: vocabularies built from slice 0 only; the GRU is trained with three seeds.

### Boundary F1 difference at equal characters per token (`rank`, mean of 3 slices)

| | 1.8 chars | 1.7 chars | 1.6 chars |
|---|---|---|---|
| B − C (1.0.0 scoring) | −0.023 | −0.028 | −0.026 |
| B − D (1.0.0 scoring) | −0.009 | −0.013 | −0.016 |
| B − C (`end_policy='skip'`) | −0.021 | −0.024 | −0.023 |
| B − D (`end_policy='skip'`) | −0.001 | +0.003 | +0.003 |

### The document-end defect

When a candidate ends at the end of a document, the score uses a fixed 1 as its right-boundary value. Frog
activation values have a median of about 0.5, so the fixed 1 sits far above the typical value (bigram values have a median of 0.84, so the
effect there is smaller). Measured: 97% of the top 5,000 frog-scored candidates occurred only at document ends,
versus 0.6% of all candidates. `end_policy='skip'` (1.1.0) ignores document-final occurrences. On boundary F1 it
narrowed the gap to the shuffled control to −0.003…+0.005 per slice (no clear advantage either way; not a statistical
equivalence test), but frog still lost to the bigram baseline on all three slices.

### Downstream BPB (lower is better)

One-layer GRU (embedding 256, hidden 512), vocabulary 8,192 (built from slice 0), 100,000
validation characters, three seeds. Every condition uses the same 1,000,000-character training text and trains on
random windows for about four passes measured in tokens, so update counts and characters per window differ between
conditions.

| Condition | Mean BPB | vs A (seeds 0/1/2) |
|---|---|---|
| C bigram rank w5 skip | 1.6749 | −0.010 (−0.004/−0.012/−0.013) |
| C bigram rank w5 | 1.6760 | −0.009 (−0.006/−0.014/−0.006) |
| B frog std w1 (FrogTok default) | 1.6824 | −0.002 (−0.000/−0.001/−0.006) |
| B frog std w1 skip | 1.6838 | −0.001 (−0.001/−0.002/−0.001) |
| A none | 1.6849 | 0 |
| B frog rank w5 | 1.6879 | +0.003 |
| B frog rank w5 skip | 1.6919 | +0.007 |
| D shuffled rank w5 | 1.6976 | +0.013 |
| D shuffled rank w5 skip | 1.6989 | +0.014 |

## Conclusions

- On this corpus and these measures, we could not confirm a benefit from frog-activation guidance: at the default it
  is close to the BPE-like baseline, and stronger guidance is worse. (On BPB, stronger frog guidance was still better
  than the shuffled control with the same settings.)
- The earlier "worse than shuffled" boundary-F1 result came mainly from the document-end defect, not from the
  activation itself.
- Simple bigram-surprisal guidance beat A on BPB for every seed (−0.010). On boundary F1, at weight 1 it had 0.02 fewer
  characters per token than A but 0.014–0.022 higher F1 on every slice (rank scaling, either end policy).
- The scale is small (300,000 characters per vocabulary, 1,000,000 for the GRU, three slices or seeds). Other languages,
  larger corpora and other LMs are untested.
- On technical text (the author's own articles, 70,000 characters, one run) frog appeared to win once; that did not
  replicate on Aozora Bunko.

## Reproducing

The corpus is built with the scripts in [tiny-lm-growth](https://github.com/kagioneko/tiny-lm-growth) (335
public-domain works by Natsume Soseki, Miyazawa Kenji and Akutagawa Ryunosuke). Neither the corpus nor any
vocabulary trained on it is included here.

```bash
git clone https://github.com/kagioneko/tiny-lm-growth
cd tiny-lm-growth
python fetch_aozora.py && python corpus_aozora.py
(cd data/aozora && sha256sum -c ../../aozora_sha256.txt)
export FROGTOK_DATA=$PWD/data

cd /path/to/frogtok
pip install . janome          # the BPB test also needs torch
cd experiments
python compare.py --corpus aozora --slice 0 --train-chars 300000 --valid-chars 100000 \
  --vocab 8192 --weights 1,5,20 --transform rank --end skip --out results/aozora_skip_rank_s0_v8192.json
python analyze.py 'aozora_skip_rank_s?_v8192.json'
python bpb.py --epochs 4 --conds A:none:0,B:std:1,C:rank:5:skip --out results/bpb_aozora.json
```

Use `--slice` 0, 1 and 2 for the three runs. `--end one` reproduces FrogTok 1.0.0 scoring.
Environment: Python 3.12.3, NumPy 2.5.5, janome 0.5.2, PyTorch 2.13.0 (CPU).
