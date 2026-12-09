#!/usr/bin/env python3
import concurrent.futures
import json
import pathlib
import sys
import urllib.request

USER_AGENT = "TableRoyale/0.1 (CC0 Asset Fetcher)"
DEFAULT_MODELS = [
    "WoodenTable_01",
    "plastic_monobloc_chair_01",
    "drawer_cabinet",
    "folding_wooden_stool",
    "BarberShopChair_01",
]


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def download_file(url: str, dest: pathlib.Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def fetch_model(model_id: str, out_root: pathlib.Path) -> str:
    data = fetch_json(f"https://api.polyhaven.com/files/{model_id}")
    gltf = data["gltf"]
    res = "1k" if "1k" in gltf else sorted(gltf.keys())[0]
    entry = gltf[res]["gltf"]

    model_dir = out_root / model_id
    tasks = [(entry["url"], model_dir / f"{model_id}.gltf")]
    for rel_path, meta in entry.get("include", {}).items():
        tasks.append((meta["url"], model_dir / rel_path))

    for url, dest in tasks:
        download_file(url, dest)
    return f"{model_id} ({res}, {len(tasks)} files)"


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    out_root = root / "raw_assets"
    models = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_MODELS

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(fetch_model, m, out_root) for m in models]
        for fut in concurrent.futures.as_completed(futs):
            print("Fetched:", fut.result())


if __name__ == "__main__":
    main()
