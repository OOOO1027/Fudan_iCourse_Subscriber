"""No external requests: verify Pages bundling with a local asset fixture."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.package_frontend import bundle, Sources


class PagesTest(TestCase):
    def test_package_scripts_wasm_and_integrity(self):
        def asset(url):
            if url.endswith(".wasm"):
                return b"\x00asm"
            return ("// " + url + "\n" + " " * 500).encode()

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "pages"
            bundle(target, fetch=asset)
            html = (target / "index.html").read_text()
            parsed = Sources()
            parsed.feed(html)
            self.assertEqual(parsed.scripts, [])
            self.assertEqual(html.count('integrity="sha384-'), 9)
            self.assertEqual(len(list(target.rglob("sql-wasm.wasm"))), 1)

    def test_download_error_stops_deployment(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            bundle(Path(tmp) / "pages", fetch=lambda _: b"<html>not found</html>")
