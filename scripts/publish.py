"""Step 8: put router D's adapter and the dataset on Hugging Face.

    uv run --group train python scripts/publish.py build
    uv run --group train hf auth login
    uv run --group train python scripts/publish.py upload

`build` only collects the files in dist/hub, so you can check them first. `upload` builds them again
and makes both repos public. The token stays where `hf auth login` puts it, never in this repo.
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "dist" / "hub"
CHOICE = ROOT / "results" / "finetune" / "choice.json"
REPOS = {
    "model": "itxmsh/awc-router-qwen3-0.6b-lora",
    "dataset": "itxmsh/awc-router-questions",
}


def build() -> None:
    adapter = ROOT / "checkpoints" / json.loads(CHOICE.read_text("utf-8"))["router_d"]
    files = {
        "model": {
            "README.md": ROOT / "hub" / "model_card.md",
            "adapter_config.json": adapter / "adapter_config.json",
            "adapter_model.safetensors": adapter / "adapter_model.safetensors",
        },
        "dataset": {
            "README.md": ROOT / "hub" / "dataset_card.md",
            **{f"{s}.jsonl": ROOT / "data" / f"{s}.jsonl" for s in ("train", "validation", "test")},
        },
    }
    shutil.rmtree(FOLDER, ignore_errors=True)
    for kind, sources in files.items():
        (FOLDER / kind).mkdir(parents=True)
        for name, source in sources.items():
            shutil.copyfile(source, FOLDER / kind / name)
            print(f"{REPOS[kind]}/{name}  {source.stat().st_size / 1e6:.2f} MB")


def upload() -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    build()
    # The model card links to the dataset, so that goes first.
    for kind in ("dataset", "model"):
        api.create_repo(REPOS[kind], repo_type=kind, private=False, exist_ok=True)
        print(api.upload_folder(repo_id=REPOS[kind], repo_type=kind, folder_path=FOLDER / kind))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = {"build": build, "upload": upload}
    parser.add_argument("part", choices=parts)
    parts[parser.parse_args().part]()


if __name__ == "__main__":
    main()
