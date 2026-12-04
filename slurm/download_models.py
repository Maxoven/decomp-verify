"""Download the pinned OpenJev checkpoints (2B and 4B) into the Hugging Face cache. Run from the repo root."""
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download

cfg = tomllib.loads(Path("configs/default.toml").read_text(encoding="utf-8"))["openjev"]
for subfolder in ("qwen3.5-2b-nli-v5", "qwen3.5-4b-nli-v5"):
    path = snapshot_download(cfg["repo"], revision=cfg["revision"],
                             allow_patterns=[f"{subfolder}/*", "code/modeling_openjev.py",
                                             "code/openjev_decide.py"])
    print("downloaded", subfolder, "->", path)
