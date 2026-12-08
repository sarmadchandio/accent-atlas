"""Publish the committed repo (code + public data bundle) to a Hugging Face Space.

Usage (from the repo root, after `huggingface-cli login` or with HF_TOKEN set):
    python deploy/huggingface/push_space.py <hf-username>/accent-atlas

Ships exactly what git tracks at HEAD (`git archive`), so uncommitted files and the
private data never leave the machine. The Space's README.md is replaced by
deploy/huggingface/SPACE_README.md, which carries the Spaces config header.
"""
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]


def main(space_id: str) -> None:
    api = HfApi()
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as stage:
        archive = Path(stage) / "head.tar"
        subprocess.run(["git", "-C", str(ROOT), "archive", "-o", str(archive), "HEAD"],
                       check=True)
        out = Path(stage) / "space"
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
        (out / "README.md").write_text(
            (ROOT / "deploy/huggingface/SPACE_README.md").read_text())
        api.upload_folder(folder_path=str(out), repo_id=space_id, repo_type="space",
                          commit_message="Sync from GitHub accent-atlas")
    print(f"Pushed. Building at https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("usage: push_space.py <hf-username>/<space-name>")
    main(sys.argv[1])
