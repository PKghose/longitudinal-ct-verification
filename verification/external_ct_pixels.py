"""Cache mask-localized external CT crops using published measurements for labels."""

import argparse
import gzip
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

import numpy as np
from PIL import Image

from external_archive_inventory import ROOT, SIZE, URL
from external_longitudinal import OUT
from mri_download import RemoteArchive


def load_volume(path):
    with gzip.open(path, "rb") as stream:
        hdr = stream.read(348)
        endian = "<" if hdr[:4] == struct.pack("<i", 348) else ">"
        if struct.unpack_from(endian + "i", hdr)[0] != 348:
            raise ValueError(f"Expected a NIfTI-1 volume: {path}")
        dim = struct.unpack_from(endian + "8h", hdr, 40)
        datatype = struct.unpack_from(endian + "h", hdr, 70)[0]
        pixel_dimensions = struct.unpack_from(endian + "8f", hdr, 76)
        spacing = pixel_dimensions[1:4]
        offset, slope, intercept = struct.unpack_from(endian + "3f", hdr, 108)
        if dim[0] != 3:
            raise ValueError(f"Expected 3 spatial dimensions: {path}")
        stream.seek(int(offset))
        dtype = np.dtype(endian + {2: "u1", 4: "i2", 8: "i4", 16: "f4", 256: "i1", 512: "u2"}[datatype])
        values = np.frombuffer(stream.read(), dtype=dtype, count=int(np.prod(dim[1:4])))
        qform, sform = struct.unpack_from(endian + "2h", hdr, 252)
        if sform > 0:
            transform = struct.unpack_from(endian + "12f", hdr, 280)
        elif qform > 0:
            transform = (*struct.unpack_from(endian + "6f", hdr, 256), pixel_dimensions[0])
        else:
            raise ValueError(f"Missing spatial transform: {path}")
        return values.reshape(dim[1:4], order="F"), spacing, transform, slope or 1, intercept if slope else 0


def crop_path(mark):
    return OUT / "crops" / f'{mark["filename"]}.{mark["lesion_label_value"]}.png'


def make_crops(image_path, mask_path, marks):
    ct, spacing, affine, slope, intercept = load_volume(image_path)
    mask, mask_spacing, mask_affine, mask_slope, mask_intercept = load_volume(mask_path)
    if (ct.shape != mask.shape or not np.allclose(spacing, mask_spacing, atol=1e-4)
            or len(affine) != len(mask_affine) or not np.allclose(affine, mask_affine, atol=1e-4)):
        raise ValueError(f"Unaligned image and mask grids: {image_path.name}")
    if (mask_slope, mask_intercept) != (1, 0):
        raise ValueError(f"Unexpected mask scaling: {mask_path.name}")
    sx, sy, _ = spacing
    for mark in marks:
        xs, ys, zs = np.where(mask == int(mark["lesion_label_value"]))
        if not len(zs):
            raise ValueError(f"Missing published lesion label: {crop_path(mark).name}")
        z = np.bincount(zs).argmax()
        x, y = xs[zs == z], ys[zs == z]
        cx, cy = (x.min() + x.max() + 1) / 2, (y.min() + y.max() + 1) / 2
        plane = ct[:, :, z].T.astype(np.float32) * slope + intercept
        field = Image.fromarray(plane).transform(
            (128, 128), Image.Transform.EXTENT,
            (cx - 40 / sx, cy - 40 / sy, cx + 40 / sx, cy + 40 / sy),
            resample=Image.Resampling.BILINEAR, fillcolor=-1000.,
        )
        pixels = np.rint(np.clip((np.asarray(field) + 1000) / 1400, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(pixels).save(crop_path(mark))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    pairs = json.loads((OUT / "pairs.json").read_text())
    grouped = {}
    for pair in sorted(pairs, key=lambda row: not row["growth"]):
        for key in ("prior", "current"):
            mark = pair[key]
            grouped.setdefault(mark["filename"], {})[mark["lesion_label_value"]] = mark
    volumes = ROOT / "hcuch" / "final-formatted"
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    crop_lock = Lock()

    def prepare_batch(batch):
        with ZipFile(args.archive or RemoteArchive(URL, SIZE)) as archive:
            for filename, labels in batch:
                marks = list(labels.values())
                if all(crop_path(mark).exists() for mark in marks):
                    continue
                example = marks[0]
                directory = Path("images") / example["region"] / example["subset"]
                paths = []
                for folder in ("images", "masks"):
                    relative = directory / folder / filename
                    local = volumes / relative
                    if not local.exists():
                        for attempt in range(3):
                            try:
                                data = archive.read("final-formatted/" + relative.as_posix())
                                break
                            except OSError:
                                if attempt == 2:
                                    raise
                        local.parent.mkdir(parents=True, exist_ok=True)
                        temporary = local.with_suffix(".partial")
                        temporary.write_bytes(data)
                        temporary.replace(local)
                    paths.append(local)
                with crop_lock:
                    make_crops(*paths, marks)
                print(f"{filename}: {len(marks)} crops", flush=True)

    items = list(grouped.items())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(prepare_batch, (items[i::args.workers] for i in range(args.workers))))


if __name__ == "__main__":
    main()
