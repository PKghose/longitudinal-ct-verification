"""Same-target prior interventions on adjudicated Deep Longitudinal Study CT."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark import DATA, growth
from download import fetch

SOURCE = ("https://huggingface.co/datasets/farrell236/DeepLesion/resolve/"
          "949d51d28ce34c598f1146c50a4c304a88cd4a28/Images_png/")
OUT = DATA.parent / "results" / "longitudinal_audit"


def key(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def scan_id(mark):
    return int(mark[0].split("/")[0].split("_")[1])


def source_index(data, split):
    raw = json.loads((data / f"dls_{split}.json").read_text())
    marks, edges = {}, set()
    for row in raw.values():
        endpoints = []
        for role in ("source", "target"):
            path = row[f"{role} recist slice"]
            x, y = row[f"{role} recist center"][:2]
            identifier = path, round(x, 1), round(y, 1)
            sx, sy, sz = row[f"{role} spacing"]
            coords = row[f"{role} recist coordinate"]
            mm = max(math.hypot((x1 - x2) * sx, (y1 - y2) * sy)
                     for x1, y1, x2, y2 in (coords[:4], coords[4:]))
            if not (mm > 0 and sx > 0 and sy > 0):
                break
            marks[identifier] = {"slice": path, "x": x, "y": y, "sx": sx, "sy": sy,
                                 "diameter_mm": mm, "thickness": sz}
            endpoints.append(identifier)
        if len(endpoints) == 2:
            earlier, later = sorted(endpoints, key=scan_id)
            if scan_id(earlier) < scan_id(later) and earlier[0].split("_")[0] == later[0].split("_")[0]:
                edges.add((earlier, later))
    return marks, sorted(edges)


def select(marks, edges, split, limit):
    by_current = defaultdict(list)
    graph = defaultdict(set)
    pairs = defaultdict(list)
    for prior, current in edges:
        by_current[current].append(prior)
        graph[prior].add(current)
        graph[current].add(prior)
        cur_mm, old_mm = marks[current]["diameter_mm"], marks[prior]["diameter_mm"]
        # Keep the two supervised classes away from the rule boundary.
        if cur_mm >= 1.35 * old_mm and cur_mm - old_mm >= 3:
            pairs[True].append((prior, current))
        elif cur_mm <= 1.15 * old_mm or cur_mm - old_mm < 1:
            pairs[False].append((prior, current))
    sampled = []
    for label in (False, True):
        candidates = sorted(pairs[label], key=key)
        sampled.extend({"id": f"{split}:pair:{key((prior,current))[:12]}",
                        "current": marks[current], "prior": marks[prior], "growth": label,
                        "patient": current[0].split("_")[0]}
                       for prior, current in candidates[:limit])
    fixed = []
    seen = set()
    for root in sorted(graph):
        if root in seen:
            continue
        component = {root}
        frontier = [root]
        while frontier:
            for point in graph[frontier.pop()] - component:
                component.add(point)
                frontier.append(point)
        seen.update(component)
        if len({scan_id(mark) for mark in component}) != len(component):
            continue
        for current in component:
            by_current[current] = sorted(prior for prior in component if scan_id(prior) < scan_id(current))
    for current, priors in by_current.items():
        mm = marks[current]["diameter_mm"]
        yes = [p for p in priors if mm >= 1.35 * marks[p]["diameter_mm"]
               and mm - marks[p]["diameter_mm"] >= 3]
        no = [p for p in priors if mm <= 1.15 * marks[p]["diameter_mm"]
              or mm - marks[p]["diameter_mm"] < 1]
        alternatives = [(a, b) for a in yes for b in no if scan_id(a) != scan_id(b)]
        if not alternatives:
            continue
        smaller, larger = max(alternatives, key=lambda pair: (
            marks[pair[1]]["diameter_mm"] - marks[pair[0]]["diameter_mm"], pair,
        ))
        competitors = [
            mark for mark in marks if mark[0].split("/")[0] == smaller[0].split("/")[0]
            and mark != smaller and math.hypot(mark[1] - smaller[1], mark[2] - smaller[2]) > 50
        ]
        fixed.append({
            "id": f"{split}:fixed:{key(current)[:12]}", "patient": current[0].split("_")[0],
            "current": marks[current], "growth_prior": marks[smaller],
            "no_growth_prior": marks[larger],
            "wrong_bookmark": marks[min(competitors)] if competitors else None,
        })
    best = {}
    for case in sorted(fixed, key=lambda c: (-int(c["wrong_bookmark"] is not None),
                                            c["id"])):
        best.setdefault(case["patient"], case)
    return sampled, list(best.values())


def fetch_slices(manifest):
    paths = set()
    for group in manifest.values():
        for case in group:
            paths.update(value["slice"] for value in case.values()
                         if isinstance(value, dict) and "slice" in value)
    def retrieve(path):
        for _ in range(3):
            try:
                return fetch(f"longitudinal_ct/{path}", SOURCE + path)
            except OSError as error:
                failure = str(error)
        return {"file": path, "error": failure}
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(retrieve, sorted(paths)))


def crop(mark):
    path = DATA / "longitudinal_ct" / mark["slice"]
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as source:
        values = np.array(source, dtype=np.float32)
    if values.ndim != 2 or values.max() < 1024:
        raise ValueError(f"Expected an original 16-bit DeepLesion image: {path}")
    # DeepLesion stores HU + 32768. Use an identical 80 mm field of view.
    hu = values - 32768
    field = Image.fromarray(hu).transform(
        (128, 128), Image.Transform.EXTENT,
        (mark["x"] - 40 / mark["sx"], mark["y"] - 40 / mark["sy"],
         mark["x"] + 40 / mark["sx"], mark["y"] + 40 / mark["sy"]),
        resample=Image.Resampling.BILINEAR, fillcolor=-1000.,
    )
    return np.round(np.clip((np.asarray(field) + 1000) / 1400, 0, 1) * 255).astype(np.uint8)


def prepare(fetch_images, train_limit, test_limit):
    manifest = {}
    for split, limit in (("train", train_limit), ("validation", 24), ("test", test_limit)):
        marks, edges = source_index(DATA, split)
        pairs, fixed = select(marks, edges, split, limit)
        manifest[f"{split}_pairs"] = pairs
        if split == "test":
            manifest["fixed_current"] = fixed
        if split in {"train", "validation"}:
            eligible = [mark for mark in marks.values() if 3 <= mark["diameter_mm"] <= 60]
            manifest[f"{split}_measurements"] = [
                {"image": mark} for mark in sorted(eligible, key=key)[:(600 if split == "train" else 120)]
            ]
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({name: len(group) for name, group in manifest.items()}, flush=True)
    if fetch_images:
        records = fetch_slices(manifest)
        (OUT / "image_sources.json").write_text(json.dumps(records, indent=2) + "\n")
        print(f"Fetched {sum('error' not in item for item in records)} of {len(records)} slices", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-images", action="store_true")
    parser.add_argument("--train-limit", type=int, default=100)
    parser.add_argument("--test-limit", type=int, default=64)
    args = parser.parse_args()
    prepare(args.fetch_images, args.train_limit, args.test_limit)


if __name__ == "__main__":
    main()
