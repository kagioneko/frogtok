# FrogTok 1.1.0

A reversible, independent research tokenizer derived from CSE-Frog experiments. [日本語](README.ja.md)

## Install and use

Python 3.9+ and NumPy 1.24+. Install from source with `pip install .`.

```python
from frogtok import FrogTok
texts = ['Hello frog!', '人工知能を研究する🐸', 'def hello():\n    return 42']
tok = FrogTok(vocab_size=4096)
tok.fit(texts)
tok.fit_frequency(texts)
for mode in ('dp', 'greedy', 'frequency'):
    ids = tok.encode('Hello カエル🐸', mode=mode)
    assert tok.decode(ids) == 'Hello カエル🐸'
tok.save('tokenizer.json')
```

`vocab_size` is the actual vocabulary count; the constructor specifies a target budget. IDs 0–255 represent bytes. BOS and EOS are outside the ordinary vocabulary; use `bos_id` and `eos_id` in the downstream model, not `decode`. Use `FrogTok.load` to restore a dictionary. Keep vocabulary, frequency table and encoding mode fixed for a trained LM. The built-in sparse activation graph is optional (`activation_weight=0` disables activation when using `fit`). It is a research derivative, not a verified equivalent of official CSE-Frog.

## Encoding modes

- `dp`: minimum token count (default).
- `greedy`: longest match.
- `frequency`: minimize summed cost `1 - lambda * log2(p)` with a training-only frequency table; default lambda 0.1. Call `fit_frequency` before use.

## Resumable training

```python
m = FrogTok(16384)
while True:
    n, total = m.fit_cached(texts, 'features.json', chunk=1000, steps=1)
    if n == total:
        break
```

Use the same ordered documents and settings on restart. Vocabulary is fitted only at completion. Use trusted local JSON checkpoints and a single writer per path. Cache data are not authenticated; the graph and corpus are reconstructed on each invocation. Caching requires the built-in sparse backend.

## Document-end handling (1.1.0)

`FrogTok(..., end_policy='one')` (default) keeps the 1.0.0 behaviour: a candidate that ends at the end of a document
uses 1 as its right-boundary signal. This inflates document-final candidates. `end_policy='skip'` ignores those
occurrences. The default is unchanged so existing vocabularies are reproducible; see `RELEASE_NOTES.md`.

## Research evidence and limitations

Prior RC2 acceptance test: 999,951 characters, 22,298 documents, 16,384 IDs, exact reference vocabulary/ID match and 1,706/1,706 exact round trips. These are historical measurements, not a fresh million-character training run on 1.0.0. 1.0.0 changed only the version identifier relative to RC2, and 1.1.0 adds an opt-in `end_policy`; see `RELEASE_NOTES.md`. Frequency-aware DP improved validation BPB in nine paired short GRU runs, but BPE retained the best mean BPB. The activation mechanism's independent benefit is unproven. Natural conversation generation was not demonstrated. No novelty, universal compression advantage or production-security claim is made. The implementation uses Python, and large training may require considerable memory.

Run `python -m unittest discover -s tests` in the full research bundle. The source-only repository candidate excludes third-party-derived fixtures and dictionaries pending redistribution review; run its standalone smoke tests instead. No public license has been selected; do not interpret possession of this archive as a grant of redistribution rights.
