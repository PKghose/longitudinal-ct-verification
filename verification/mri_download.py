"""Selectively download MSLesSeg archive members through HTTP Range."""

import io
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from download import DATA


class RemoteArchive(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative archive position")
        return self.position

    def read(self, size=-1):
        start = self.position
        end = min(self.size, self.size if size < 0 else start + size)
        if end <= start:
            return b""
        request = Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urlopen(request, timeout=45) as response:
            expected = f"bytes {start}-{end - 1}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Unexpected archive range for {expected}")
            data = response.read()
        if len(data) != end - start:
            raise OSError("Incomplete archive range")
        self.position = end
        return data


def main():
    record = json.loads((DATA / "mslesseg_record.json").read_text())
    entry = next(item for item in record["files"] if item["name"] == "MSLesSeg Dataset.zip")
    with ZipFile(RemoteArchive(entry["download_url"], entry["size"])) as archive:
        if len(sys.argv) == 1:
            (DATA / "mri_archive_members.txt").write_text("\n".join(archive.namelist()))
            print("\n".join(archive.namelist()[:35]))
            return
        names = sys.argv[1:]
        if names == ["--longitudinal"]:
            masks = [name for name in archive.namelist()
                     if re.search(r"/train/P\d+/T\d+/P\d+_T\d+_MASK\.nii\.gz$", name)]
            count = Counter(Path(name).parts[-3] for name in masks)
            names = [name for name in masks if count[Path(name).parts[-3]] >= 2]
            examples = set(sorted(patient for patient in count if count[patient] >= 2)[:2])
            names += [name.replace("_MASK", "_FLAIR") for name in names
                      if Path(name).parts[-3] in examples]
        items = [archive.getinfo(name) for name in names]

    def download(item):
        path = DATA / "mri" / Path(item.filename).name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            remote = RemoteArchive(entry["download_url"], entry["size"])
            remote.seek(item.header_offset)
            header = remote.read(30)
            if header[:4] != b"PK\x03\x04" or item.compress_type not in (0, 8):
                raise ValueError(f"Unsupported archive member {item.filename}")
            offset = int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little")
            remote.seek(offset, 1)
            content = remote.read(item.compress_size)
            from zlib import crc32, decompress
            if item.compress_type == 8:
                content = decompress(content, -15)
            if len(content) != item.file_size or crc32(content) != item.CRC:
                raise ValueError(f"Corrupt archive member {item.filename}")
            temp = path.with_suffix(".partial")
            temp.write_bytes(content)
            temp.replace(path)
        return {"member": item.filename, "bytes": path.stat().st_size, "crc32": f"{item.CRC:08x}"}

    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(download, items))
    (DATA / "mri_download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Fetched {len(manifest)} MRI archive members")


if __name__ == "__main__":
    main()
