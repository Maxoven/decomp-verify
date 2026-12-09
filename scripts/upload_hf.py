"""Upload fine-tuned validators to a Hugging Face model repository (run on Roihu).

    python scripts/upload_hf.py <user>/<repo name> [folder ...] [--models DIR] [--card-only]

Without folder names the two models of the first run are uploaded (openjev4b-lora, qwen4b-lora). The access
token is read from ~/.hf_token (one line, chmod 600) and is never printed. The repository is created private
if it does not exist; make it public in its settings when it is ready. Model card:
runs/ft_models/MODEL_CARD.md. SHA256SUMS in the models directory gets the checksums of the weight and config
files of the uploaded folders and is uploaded as well.
"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("repo")
parser.add_argument("folders", nargs="*", default=["openjev4b-lora", "qwen4b-lora"])
parser.add_argument("--models", default="/scratch/project_2022875/ft")
parser.add_argument("--card-only", action="store_true", help="upload only the model card")
args = parser.parse_args()
models = Path(args.models)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


token_file = Path.home() / ".hf_token"
if token_file.stat().st_mode & 0o077:
    raise SystemExit(f"{token_file} is readable by others: chmod 600 it first")
api = HfApi(token=token_file.read_text(encoding="utf-8").strip())
print("account:", api.whoami()["name"])
api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
api.upload_file(path_or_fileobj="runs/ft_models/MODEL_CARD.md", path_in_repo="README.md", repo_id=args.repo,
                commit_message="Update the model card")
if not args.card_only:
    sums_file = models / "SHA256SUMS"
    sums = {}
    if sums_file.exists():
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value, name = line.split(maxsplit=1)
                sums[name.strip()] = value
    for folder in args.folders:
        for name in ("model.safetensors", "config.json"):
            sums[f"{folder}/{name}"] = sha256(models / folder / name)
            print("sha256", f"{folder}/{name}", sums[f"{folder}/{name}"], flush=True)
    sums_file.write_text("".join(f"{value}  {name}\n" for name, value in sums.items()), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(sums_file), path_in_repo="SHA256SUMS", repo_id=args.repo,
                    commit_message="Update the checksums")
    for folder in args.folders:
        print("uploading", folder, flush=True)
        api.upload_folder(folder_path=str(models / folder), path_in_repo=folder, repo_id=args.repo,
                          commit_message=f"Add {folder}")
print("done:", f"https://huggingface.co/{args.repo}")
