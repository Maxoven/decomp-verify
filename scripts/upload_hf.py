"""Upload the fine-tuned validators to a Hugging Face model repository (run on Roihu).

    python scripts/upload_hf.py <user>/<repo name>

The access token is read from ~/.hf_token (one line, chmod 600) and is never printed. The repository is
created private if it does not exist; make it public in its settings when it is ready. Model card: runs/ft_models/MODEL_CARD.md.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

repo = sys.argv[1]
models = Path(sys.argv[2] if len(sys.argv) > 2 else "/scratch/project_2022875/ft")
token_file = Path.home() / ".hf_token"
if token_file.stat().st_mode & 0o077:
    raise SystemExit(f"{token_file} is readable by others: chmod 600 it first")
api = HfApi(token=token_file.read_text(encoding="utf-8").strip())
print("account:", api.whoami()["name"])
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="runs/ft_models/MODEL_CARD.md", path_in_repo="README.md", repo_id=repo)
api.upload_file(path_or_fileobj=str(models / "SHA256SUMS"), path_in_repo="SHA256SUMS", repo_id=repo)
for name in ("openjev4b-lora", "qwen4b-lora"):
    print("uploading", name, flush=True)
    api.upload_folder(folder_path=str(models / name), path_in_repo=name, repo_id=repo,
                      commit_message=f"Add {name}")
print("done:", f"https://huggingface.co/{repo}")
