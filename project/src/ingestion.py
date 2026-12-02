"""Download the small official feature tables; keep immutable source provenance."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_sources(raw_dir, download=False):
    sources = json.loads((ROOT / "sources.json").read_text())
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    provenance = []
    for source in sources["files"]:
        path = raw_dir / source["filename"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} is missing. Run main.py --download first.")
            print(f"Downloading official SWELL-KW file: {source['filename']}", flush=True)
            with urlopen(source["url"], timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != source["download_sha256"]:
                raise ValueError(f"Source changed: {source['filename']}; audit before updating sources.json")
            path.write_bytes(payload)
        if digest(path) != source["download_sha256"]:
            raise ValueError(f"Raw source checksum mismatch: {path}")
        provenance.append({**source, "verified_sha256": digest(path)})
    return {"dataset": sources["dataset"], "doi": sources["doi"],
            "version": sources["version"], "license": sources["license"], "files": provenance}
