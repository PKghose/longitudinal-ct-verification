"""Download public RECIST archive metadata without transferring all CT volumes."""

import json
from pathlib import Path
from zipfile import ZipFile

from mri_download import RemoteArchive

ROOT = Path(__file__).parent / "data" / "external"
URL = "https://zenodo.org/records/17788162/files/final-formatted.zip?download=1"
SIZE = 4661273139


def main():
    destination = ROOT / "hcuch"
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(RemoteArchive(URL, SIZE)) as archive:
        entries = archive.infolist()
        (destination / "members.json").write_text(json.dumps(
            {entry.filename: entry.file_size for entry in entries}, indent=2))
        for entry in entries:
            member = Path(entry.filename)
            if member.suffix.lower() not in {".csv", ".json", ".tsv"}:
                continue
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe archive path {member}")
            target = destination / member
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
            print(member, flush=True)


if __name__ == "__main__":
    main()
