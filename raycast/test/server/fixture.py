"""Build what the Raycast server tests run against: a tiny random-weight model, a small folder of
files indexed with it, and saved Watch settings. Prints a JSON description on the last line.

Run with the repo's Python environment:  python raycast/test/server/fixture.py OUT_DIR
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

from _tiny_torch_model import build_tiny_checkpoint  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = build_tiny_checkpoint(out / "tiny-model")

    root = out / "files"
    (root / "notes").mkdir(parents=True, exist_ok=True)
    (root / "pictures").mkdir(parents=True, exist_ok=True)
    (root / "notes" / "cat.txt").write_text("the cat is a photo of the cat . hello world\n" * 3, encoding="utf-8")
    (root / "notes" / "dog.md").write_text("# dog\n\nthe dog and the song of the dog . music\n", encoding="utf-8")
    (root / "notes" / "hola.txt").write_text("hola gracias el perro un gato\n", encoding="utf-8")

    from PIL import Image

    Image.new("RGB", (96, 64), (200, 40, 40)).save(root / "pictures" / "red.png")
    Image.new("RGB", (64, 96), (40, 40, 200)).save(root / "pictures" / "blue.jpg")

    db = out / "index_v2.db"
    env = {
        **os.environ,
        "EGEMMA2_BACKEND": "torch",
        "EGEMMA2_DEVICE": "cpu",
        "EGEMMA2_DTYPE": "fp32",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    subprocess.run(
        [sys.executable, "-m", "egemma2.cli", "index", "--deep", str(root), "--db", str(db),
         "--model", str(model), "--quiet"],
        check=True, env=env, stdout=sys.stderr,
    )

    config = out / "watch_config.json"
    config.write_text(json.dumps({
        "version": 1, "folders": [str(root)], "allow": [], "deny": [str(root / "notes" / "secret")],
        "include": [], "scope": "personal", "max_minutes": 1, "on_battery": True,
    }), encoding="utf-8")

    print(json.dumps({
        "model": str(model), "db": str(db), "root": str(root), "config": str(config),
        "state_dir": str(out / "watch_state"),
    }))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
