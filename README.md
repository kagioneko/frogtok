# FrogTok 1.1.0

A reversible research tokenizer derived from CSE-Frog experiments. [日本語](README.ja.md)

FrogTok builds its vocabulary like BPE (merge the most frequent adjacent pair, repeatedly) but reorders merges by
`count × exp(weight × score)`, where the score comes from reading text with a CSE-Frog-style activation graph.

**Status: a research record, not a better tokenizer.** In our tests on Japanese text, activation guidance gave no
measurable benefit over the BPE-like baseline, while a simple character-bigram surprisal score did slightly better
(downstream BPB −0.010). We also found and fixed a scoring defect at document ends. Details, numbers and
reproduction steps are in [`experiments/`](experiments/README.md).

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

- [`experiments/`](experiments/README.md): activation vs. bigram surprisal vs. shuffled scores, compared at equal
  characters per token (morpheme-boundary F1) and by downstream GRU BPB on Aozora Bunko (boundary F1: three training slices; BPB: one slice, three seeds).
- Earlier history (RC2): 999,951 characters, 22,298 documents, 16,384 IDs, exact reference vocabulary/ID match and
  1,706/1,706 exact round trips. 1.0.0 changed only the version identifier relative to RC2. Frequency-aware DP improved
  validation BPB in nine paired short GRU runs, but BPE kept the best mean BPB.
- No claim of novelty, general compression advantage, natural-conversation ability or production security is made.
  The implementation is pure Python and large training may need considerable memory.

## Tests

`python -m unittest discover -s tests`. Third-party corpora and vocabularies trained on them are not included.

## License

MIT, the same as CSE-Frog. See `LICENSE`.
