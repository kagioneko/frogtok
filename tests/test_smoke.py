import unittest
from frogtok import FrogTok, __version__
class Smoke(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(__version__, '1.1.0')
        m = FrogTok(512).fit(['Hello frog', '人工知能を研究する🐸']).fit_frequency(['Hello frog', '人工知能を研究する🐸'])
        for mode in ('dp','greedy','frequency'):
            for text in ('', 'hello🐸', '人工知能', 'x\n\t', '𐍈e\u0301'):
                self.assertEqual(m.decode(m.encode(text,mode=mode)),text)
