import os, tempfile, unittest
from frogtok import FrogTok
from frogtok._sparse import graph
from frogtok._features import features

DOCS = ['Hello frog', '人工知能を研究する🐸', 'カエルが鳴いた。', 'カエルが跳ねた。', 'frog says hello']


class EndPolicy(unittest.TestCase):
    def test_default_is_one(self):
        self.assertEqual(FrogTok(512).end_policy, 'one')

    def test_invalid(self):
        with self.assertRaises(ValueError):
            FrogTok(512, end_policy='zero')

    def test_skip_drops_document_final_only_candidates(self):
        ids, d, w, *_ = graph(DOCS)
        one = features(DOCS, ids, d, w, 'none', 8, 'one')
        skip = features(DOCS, ids, d, w, 'none', 8, 'skip')
        self.assertIn('た。', one)            # 文書末尾にしか出ない
        self.assertNotIn('た。', skip)
        self.assertIn('カエ', skip)           # 末尾以外にも出る候補は残る
        self.assertLess(len(skip), len(one))

    def test_save_load_keeps_policy(self):
        m = FrogTok(512, end_policy='skip').fit(DOCS)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, 't.json'); m.save(p)
            r = FrogTok.load(p)
        self.assertEqual(r.end_policy, 'skip')
        self.assertEqual(r.vocab, m.vocab)

    def test_cached_matches_fit(self):
        for policy in ('one', 'skip'):
            ref = FrogTok(512, end_policy=policy).fit(DOCS)
            with tempfile.TemporaryDirectory() as tmp:
                m = FrogTok(512, end_policy=policy)
                n, total = m.fit_cached(DOCS, os.path.join(tmp, 'f.json'), chunk=2)
            self.assertEqual((n, total), (len(DOCS), len(DOCS)))
            self.assertEqual(m.vocab, ref.vocab)

    def test_roundtrip_skip(self):
        m = FrogTok(512, end_policy='skip').fit(DOCS).fit_frequency(DOCS)
        for mode in ('dp', 'greedy', 'frequency'):
            for text in ('', 'カエル🐸', 'x\n\t', '𐍈é'):
                self.assertEqual(m.decode(m.encode(text, mode=mode)), text)


if __name__ == '__main__':
    unittest.main()
