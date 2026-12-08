"""Fetch public benchmark inputs and record checksums."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "nih_metadata.csv": "https://raw.githubusercontent.com/FunFighter/NIHChestXray/master/Data_Entry_2017.csv",
    "dls_test.json": "https://raw.githubusercontent.com/JimmyCai91/DLT/master/data/test.json",
    "dls_train.json": "https://raw.githubusercontent.com/JimmyCai91/DLT/main/data/train.json",
    "dls_validation.json": "https://raw.githubusercontent.com/JimmyCai91/DLT/main/data/valid.json",
    "deeplesion_metadata.csv": "https://huggingface.co/datasets/farrell236/DeepLesion/resolve/751c4f976f7568600ab584b0c9732d8866a60637/DL_info.csv",
    "msseg2_record.json": "https://zenodo.org/api/records/5552675",
    "mslesseg_record.json": "https://api.figshare.com/v2/articles/27919209",
    "model_audit/pneumoniamnist_128.npz": "https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1",
    "external/squad_train-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
    "external/squad_dev-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
    "external/NLST-New-lesion-LongCT_pointannotations_all_dicomslices_pnl.xlsx": "https://www.cancerimagingarchive.net/wp-content/uploads/NLST-New-lesion-LongCT_pointannotations_all_dicomslices_pnl.xlsx",
    "external/NLST-New-lesion-LongCT_regpairs_all.xlsx": "https://www.cancerimagingarchive.net/wp-content/uploads/NLST-New-lesion-LongCT_regpairs_all.xlsx",
    "external/transferlist_nii_pathnamesabbrev_20240710.csv": "https://www.cancerimagingarchive.net/wp-content/uploads/transferlist_nii_pathnamesabbrev_20240710.csv",
}


def fetch(name, url):
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = Request(url, headers={"User-Agent": "radiology-verification-research/0.1"})
        with urlopen(request, timeout=30) as response:
            content = response.read()
        if not content or content.lstrip().startswith((b"<!DOCTYPE", b"<html")):
            raise ValueError(f"Unexpected response from {url}")
        temp = path.with_suffix(".partial")
        temp.write_bytes(content)
        temp.replace(path)
    content = path.read_bytes()
    return {
        "file": name, "url": url, "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct-only", action="store_true", help="Download DLS splits and DeepLesion metadata.")
    args = parser.parse_args()
    sources = {name: url for name, url in SOURCES.items()
               if not args.ct_only or name.startswith(("dls_", "deeplesion_"))}
    manifest = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {name: pool.submit(fetch, name, url) for name, url in sources.items()}
        for name, job in jobs.items():
            try:
                record = job.result()
                manifest.append(record)
                print(name, record["bytes"], flush=True)
            except (OSError, ValueError) as exc:
                print(f"{name}: {exc}", flush=True)
    (DATA / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
