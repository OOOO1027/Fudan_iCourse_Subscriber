"""Bundle pinned third-party scripts on the Pages runner, outside the source tree."""
import base64
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlparse


class Sources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        src = dict(attrs).get("src", "")
        if tag == "script" and src.startswith("https://"):
            self.scripts.append(src)


def download(url):
    return subprocess.check_output(["curl", "--proto", "=https", "--proto-redir", "=https",
        "--retry", "2", "--max-time", "45", "-fsSL", url])


def bundle(target, fetch=download):
    shutil.copytree(Path(__file__).resolve().parents[1] / "frontend", target)
    entry = target / "index.html"
    html = entry.read_text(encoding="utf-8")
    sources = Sources()
    sources.feed(html)
    for url in sources.scripts:
        if urlparse(url).hostname not in {"cdn.tailwindcss.com", "cdnjs.cloudflare.com", "cdn.jsdelivr.net"}:
            raise ValueError("Unexpected frontend dependency host")
        data = fetch(url)
        if len(data) < 500 or data.lstrip().startswith(b"<"):
            raise ValueError(f"Invalid dependency: {url}")
        digest = hashlib.sha384(data).digest()
        sri = base64.b64encode(digest).decode("ascii")
        name = "tailwind.js" if "cdn.tailwindcss.com/" in url else url.rsplit("/", 1)[1]
        asset = target / "vendor" / digest.hex()[:16] / name
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(data)
        if name == "sql-wasm.js":
            wasm = fetch(url.removesuffix(".js") + ".wasm")
            if not wasm.startswith(b"\x00asm"):
                raise ValueError("SQL WebAssembly download failed")
            asset.with_suffix(".wasm").write_bytes(wasm)
        html = html.replace(f'src="{url}"',
                            f'src="{asset.relative_to(target).as_posix()}" integrity="sha384-{sri}"')
    entry.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
