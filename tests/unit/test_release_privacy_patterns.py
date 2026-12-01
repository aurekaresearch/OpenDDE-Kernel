"""Release scanning rules do not embed an individual developer's identifiers."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location("release_audit", ROOT / "scripts/audit_release_bundle.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ReleasePrivacyPatterns(unittest.TestCase):
    def test_generic_personal_and_site_paths_detected(self):
        pattern = MODULE.TEXT_PATTERNS["internal_path"]
        # Construct synthetic user paths so the source archive itself can
        # pass the same scanner without excluding this regression test.
        paths = [root + b"/" + b"example/project"
                 for root in (b"/Users", b"/home", b"/data", b"/data-3")]
        hosts = [prefix + b"-01-" + b"example" for prefix in (b"xm", b"kr")]
        for value in paths + hosts:
            with self.subTest(value=value):
                self.assertIsNotNone(pattern.search(value))

    def test_portable_paths_and_public_urls_are_not_personal_paths(self):
        pattern = MODULE.TEXT_PATTERNS["internal_path"]
        for value in (b"src/opendde_kernel/api.py", b"docs/assets/normal.csv",
                      b"https://github.com/NVIDIA/cutlass", b"/path/to/weights.pt",
                      b"tests/data/eval/model.h5", b"esm/data/tables.json"):
            with self.subTest(value=value):
                self.assertIsNone(pattern.search(value))


if __name__ == "__main__":
    unittest.main()
