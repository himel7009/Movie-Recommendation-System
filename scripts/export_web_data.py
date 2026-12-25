"""
Export the catalogue for the browser demo at
https://himel7009.github.io/demos/cinematch/

Usage: python scripts/export_web_data.py path/to/demos/cinematch
"""
import gzip
import json
import sys
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parent.parent / "catalogue.json.gz"
MATCHES = 10


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


def export(folder):
    with gzip.open(CATALOGUE, "rt", encoding="utf-8") as f:
        films = json.load(f)
    # Synopses are most of the size, so the page loads them separately
    write(folder / "films.json", [
        [m["title"], m["year"], m["rating"], m["genres"], m["director"], m["cast"], m["matches"][:MATCHES]]
        for m in films
    ])
    write(folder / "overviews.json", [m["overview"] for m in films])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    export(Path(sys.argv[1]))
