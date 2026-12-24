import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
from urllib.request import Request, urlopen

from configs.config import RAW_DIR

RECIFINE_REPO = "nuhuibrahim/recifine"
EPICURIOUS_URL = (
    "https://raw.githubusercontent.com/josephrmartinez/"
    "recipe-dataset/main/13k-recipes.csv"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        columns = next(csv.reader(file), [])
    if not required <= {column.strip().lower() for column in columns}:
        raise ValueError(f"Unexpected columns in {path}: {columns}")
    return {
        "file": str(path.relative_to(RAW_DIR)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "columns": columns,
    }


def download_epicurious():
    destination = RAW_DIR / "epicurious" / "13k-recipes.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = {"title", "ingredients", "instructions"}
    if destination.exists():
        record = describe_csv(destination, required)
        print(f"Already available: {destination}")
        return {"url": EPICURIOUS_URL, "files": [record]}
    part = destination.with_suffix(".csv.part")
    for attempt in range(3):
        try:
            request = Request(EPICURIOUS_URL, headers={"User-Agent": "SLM-Recipe-V3"})
            with urlopen(request, timeout=60) as response, part.open("wb") as file:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, file, length=1024 * 1024)
            if expected and part.stat().st_size != int(expected):
                raise OSError("Incomplete Epicurious download")
            describe_csv(part, required)
            part.replace(destination)
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    record = describe_csv(destination, required)
    print(f"Downloaded: {destination} ({record['bytes'] / 1024**2:.1f} MiB)")
    return {"url": EPICURIOUS_URL, "files": [record]}


def download_recifine():
    from huggingface_hub import HfApi, hf_hub_download

    destination = RAW_DIR / "recifine"
    destination.mkdir(parents=True, exist_ok=True)
    info = HfApi().dataset_info(RECIFINE_REPO, files_metadata=True)
    files = [item for item in info.siblings or [] if item.rfilename.lower().endswith(".csv")]
    if not files or not info.sha:
        raise RuntimeError("ReciFine CSV files or repository revision could not be located")
    required = {"title", "ingredients", "directions", "ner", "food_state", "action_by_chef"}
    records = []
    for item in files:
        print(f"Downloading ReciFine: {item.rfilename}")
        path = None
        for attempt in range(3):
            try:
                path = Path(hf_hub_download(
                    repo_id=RECIFINE_REPO, repo_type="dataset",
                    filename=item.rfilename, revision=info.sha,
                    local_dir=destination,
                ))
                if item.size is not None and path.stat().st_size != item.size:
                    raise OSError(f"Size mismatch: {path}")
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        records.append(describe_csv(path, required))
    return {"repo": RECIFINE_REPO, "revision": info.sha, "files": records}


def main():
    parser = argparse.ArgumentParser(description="Download V3 recipe datasets")
    parser.add_argument("--dataset", choices=["all", "recifine", "epicurious"], default="all")
    parser.add_argument("--accept-research-terms", action="store_true",
                        help="Confirm you have reviewed the ReciFine and RecipeNLG noncommercial terms")
    args = parser.parse_args()
    if args.dataset in ("all", "recifine") and not args.accept_research_terms:
        parser.error("Review https://huggingface.co/datasets/nuhuibrahim/recifine and "
                     "https://recipenlg.cs.put.poznan.pl/dataset before using --accept-research-terms")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_DIR / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    jobs = []
    if args.dataset in ("all", "epicurious"):
        jobs.append(("epicurious", download_epicurious))
    if args.dataset in ("all", "recifine"):
        jobs.append(("recifine", download_recifine))
    for name, job in jobs:
        manifest[name] = job()
        temporary = manifest_path.with_suffix(".json.part")
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    print(f"Dataset manifest: {manifest_path}")


if __name__ == "__main__":
    main()
