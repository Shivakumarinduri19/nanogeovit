"""Push NanoGeoViT (safetensors + config.json + code + LULC map) to Hugging Face Hub.

Usage:
    1. Log in once:
       python -m huggingface_hub.commands.huggingface_cli login
    2. Push to your repo:
       python push_to_hf.py --repo-id shivakumarinduri/nanogeovit
"""

import argparse
from pathlib import Path
import torch
from huggingface_hub import HfApi

from model import NanoGeoViT

FILES_TO_UPLOAD = [
    "README.md",
    "model.py",
    "dataset.py",
    "train.py",
    "validate.py",
    "test.py",
    "map.py",
    "outputs/final_lulc_map.png",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="shivakumarinduri/nanogeovit")
    ap.add_argument("--ckpt", default="checkpoints/nanogeovit_best.pt")
    ap.add_argument("--private", action="store_true", help="Create a private repository")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt

    model = NanoGeoViT()
    model.load_state_dict(state_dict)
    model.eval()

    print(f"Pushing safetensors + config.json to {args.repo_id} ...")
    model.push_to_hub(
        args.repo_id,
        private=args.private,
        commit_message="Add PyTorchModelHubMixin support and safetensors weights",
    )

    api = HfApi()
    root = Path(__file__).resolve().parent
    for rel_path in FILES_TO_UPLOAD:
        file_path = root / rel_path
        if not file_path.exists():
            print(f"Skipping missing file: {rel_path}")
            continue
        print(f"Uploading {rel_path} ...")
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=rel_path,
            repo_id=args.repo_id,
            repo_type="model",
        )

    print(f"\nDone! View your model at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
