# 1.1.0

Released under the MIT License, the same as CSE-Frog (`LICENSE`).

Adds `end_policy` (`'one'` default, `'skip'`) to `FrogTok`, `fit_cached`, the dense backend and `OfficialFeatures`.
The activation-to-vocabulary score uses the mean boundary signal at both ends of a candidate. At the end of a
document there is no right boundary, and 1.0.0 substitutes the maximum value 1. Because the activation signal has a
median of about 0.5, this makes document-final substrings dominate the highest scores (on a 300,000-character Aozora
sample, 97% of the top 5,000 candidates occurred only at document ends, versus 0.6% overall). `'skip'` ignores
document-final occurrences, so candidates seen only there receive no activation score.

The default stays `'one'`: with default settings 1.1.0 reproduces the 1.0.0 vocabulary exactly (checked on four
configurations). Saved tokenizers record `end_policy`; older files load as `'one'`. Feature caches written by 1.0.0 are
invalidated because the cache signature includes the source code.

In our comparison (matched characters per token, three corpus slices, and a small GRU BPB test), `'skip'` narrowed the
boundary-F1 gap to a shuffled-score control (no clear advantage either way) and did not outperform a simple
character-bigram surprisal score. See the
experiment notes before relying on either policy.

# 1.0.0

Promotes RC2 after T5-F3 acceptance. No algorithm changes from RC2. New version identifier, bilingual documentation and packaging. Historical acceptance: 999951 characters, 22298 documents, 16384 vocabulary IDs, exact ID mapping, 1706 round trips. Frequency-aware DP remains optional. Public distribution and license selection are pending.
