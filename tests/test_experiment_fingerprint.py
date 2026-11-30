import shutil, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Fingerprint(unittest.TestCase):
    """実験コードや frogtok 本体が変わると指紋が変わり、bpb.py の再開が拒否されること。"""

    def _load(self, exp_dir):
        sys.path.insert(0, str(exp_dir))
        try:
            import importlib
            if 'fingerprint' in sys.modules:
                del sys.modules['fingerprint']
            return importlib.import_module('fingerprint')
        finally:
            sys.path.remove(str(exp_dir))

    def test_changes_when_experiment_code_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / 'experiments'
            shutil.copytree(ROOT / 'experiments', exp, ignore=shutil.ignore_patterns('results', '__pycache__'))
            fp = self._load(exp)
            before = fp.code_fingerprint()
            self.assertEqual(before, fp.code_fingerprint())
            p = exp / 'compare.py'
            p.write_text(p.read_text() + '\n# changed\n')
            self.assertNotEqual(before['sources_sha256'], fp.code_fingerprint()['sources_sha256'])

    def test_changes_when_frogtok_source_changes(self):
        import frogtok
        fp = self._load(ROOT / 'experiments')
        real = frogtok.__file__
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / 'frogtok'
            shutil.copytree(Path(real).parent, pkg, ignore=shutil.ignore_patterns('__pycache__'))
            try:
                frogtok.__file__ = str(pkg / '__init__.py')
                before = fp.code_fingerprint()['sources_sha256']
                f = pkg / '_fit.py'
                f.write_text(f.read_text() + '\n# changed\n')
                self.assertNotEqual(before, fp.code_fingerprint()['sources_sha256'])
            finally:
                frogtok.__file__ = real

if __name__ == '__main__':
    unittest.main()
