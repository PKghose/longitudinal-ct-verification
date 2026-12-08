"""Pixel-intervention audit for radiograph classifiers and a local medical VLM."""

import argparse
import base64
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from benchmark import DATA, write_csv

HERE = Path(__file__).resolve().parent
SET = DATA / "model_audit" / "pneumoniamnist_128.npz"
PROMPT = ("Given this pediatric chest radiograph, classify the image as NORMAL or PNEUMONIA. "
          "If the image is missing or insufficient, answer INSUFFICIENT. Output one word only.")


def shared_pairs(labels):
    rng = np.random.default_rng(2026)
    return np.stack([rng.choice(np.flatnonzero(labels == target), 4, replace=False)
                     for target in (0, 1)], axis=1)


def shuffled(image):
    dim = image.shape[0]
    grid = 4
    tile = dim // grid
    order = np.random.default_rng(739).permutation(grid * grid)
    patches = image.reshape(grid, tile, grid, tile).transpose(0, 2, 1, 3)
    return patches.reshape(grid * grid, tile, tile)[order].reshape(grid, grid, tile, tile).transpose(
        0, 2, 1, 3).reshape(dim, dim)


def border(image):
    edited = image.copy()
    width = image.shape[0] // 32
    edited[:width] = 0
    edited[-width:] = 0
    edited[:, :width] = 0
    edited[:, -width:] = 0
    return edited


def metrics(rows, indices, labels):
    groups = {}
    for condition in ("clean", "shuffle", "border", "opposite_hint", "blank", "text_only"):
        observed = {row["index"]: row["prediction"] for row in rows if row["condition"] == condition}
        if not observed:
            continue
        predictions = [observed.get(int(i), -2) for i in indices]
        truth = labels[indices]
        valid = [i for i, prediction in enumerate(predictions) if prediction != -2]
        if not valid:
            continue
        condition_result = {
            "cases": len(valid),
            "accuracy": sum(predictions[i] == truth[i] for i in valid) / len(valid),
            "balanced_accuracy": float(np.mean([
                np.mean([predictions[i] == truth[i] for i in valid if truth[i] == label])
                for label in set(truth[valid])
            ])),
            "insufficient": sum(predictions[i] == -1 for i in valid),
            "invalid": sum(predictions[i] == -3 for i in valid),
        }
        if condition != "clean":
            clean = {row["index"]: row["prediction"] for row in rows if row["condition"] == "clean"}
            paired = [i for i in valid if int(indices[i]) in clean]
            if paired:
                condition_result["changed_from_clean"] = sum(
                    predictions[i] != clean[int(indices[i])] for i in paired
                ) / len(paired)
        groups[condition] = condition_result
    return groups


def paired_clean(rows, pairs):
    clean = {row["index"]: row["prediction"] for row in rows if row["condition"] == "clean"}
    complete = [(int(a), int(b)) for a, b in pairs if int(a) in clean and int(b) in clean]
    return {
        "pairs": len(complete),
        "both_correct": sum(clean[a] == 0 and clean[b] == 1 for a, b in complete),
        "prediction_changes": sum(clean[a] != clean[b] for a, b in complete),
    }


def read_dataset(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def run_classifiers(data, out, seeds, epochs):
    sys.path.append(str(HERE / "model_audit_runtime"))
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    class CNN(nn.Sequential):
        def __init__(self):
            super().__init__(
                nn.Conv2d(1, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.GELU(),
                nn.Conv2d(16, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.GELU(),
                nn.Conv2d(24, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
                nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.GELU(),
                nn.Flatten(), nn.Linear(48 * 4 * 4, 40), nn.GELU(), nn.Linear(40, 2),
            )

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(1, 48, 8, 8)
            self.pos = nn.Parameter(torch.zeros(1, 64, 48))
            layer = nn.TransformerEncoderLayer(
                48, 4, dim_feedforward=96, batch_first=True, norm_first=True, activation="gelu",
            )
            self.encode = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 2))

        def forward(self, x):
            tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
            return self.head(self.encode(tokens).mean(1))

    def images_tensor(images):
        images = torch.from_numpy(np.ascontiguousarray(images)).float().unsqueeze(1) / 255
        return F.avg_pool2d(images, 2) * 2 - 1

    def scores(model, images):
        with torch.inference_mode():
            return np.concatenate([model(batch).softmax(1)[:, 1].numpy()
                                   for batch in images_tensor(images).split(64)])

    labels = data["test_labels"].ravel()
    train_labels = torch.from_numpy(data["train_labels"].ravel()).long()
    val_labels = data["val_labels"].ravel()
    train = TensorDataset(images_tensor(data["train_images"]), train_labels)
    torch.set_num_threads(2)
    weight = len(train_labels) / (2 * torch.bincount(train_labels))
    summary = []
    all_predictions = []
    variants = {
        "clean": data["test_images"],
        "shuffle": np.stack([shuffled(image) for image in data["test_images"]]),
        "border": np.stack([border(image) for image in data["test_images"]]),
    }
    pairs = shared_pairs(labels)
    for architecture in (CNN, ViT):
        for seed in seeds:
            torch.manual_seed(seed)
            model = architecture()
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
            loader = DataLoader(train, batch_size=64, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            best = -1.
            for epoch in range(epochs):
                model.train()
                for x, y in loader:
                    opt.zero_grad()
                    F.cross_entropy(model(x), y, weight=weight).backward()
                    opt.step()
                model.eval()
                pred = scores(model, data["val_images"]) >= 0.5
                val = np.mean([np.mean(pred[val_labels == c] == c) for c in (0, 1)])
                if val > best:
                    best = val
                    checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
                print(architecture.__name__, seed, epoch + 1, f"val_bal_acc={val:.3f}", flush=True)
            model.load_state_dict(checkpoint)
            rows = []
            for condition, images in variants.items():
                for i, value in enumerate(scores(model, images)):
                    rows.append({"index": i, "condition": condition, "prediction": int(value >= 0.5),
                                 "p_pneumonia": value, "model": architecture.__name__, "seed": seed})
            all_predictions.extend(rows)
            summary.append({
                "model": architecture.__name__, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                "validation_balanced_accuracy": float(best),
                "full_test": metrics(rows, np.arange(len(labels)), labels),
                "shared_subset": metrics(rows, pairs.ravel(), labels),
                "shared_pairs": paired_clean(rows, pairs),
            })
            (out / "classifiers_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            write_csv(out / "classifiers_predictions.csv", all_predictions)


def png_url(image):
    handle = io.BytesIO()
    Image.fromarray(image).save(handle, format="PNG")
    return "data:image/png;base64," + base64.b64encode(handle.getvalue()).decode()


def run_vlm(data, out, model_dir, port):
    endpoint = f"http://127.0.0.1:{port}"
    labels = data["test_labels"].ravel()
    pairs = shared_pairs(labels)
    instances = []
    for index in pairs.ravel():
        image = data["test_images"][index]
        opposite = "NORMAL" if labels[index] == 1 else "PNEUMONIA"
        instances.extend(((int(index), "clean", image, ""),
                          (int(index), "opposite_hint", image, f" An unverified preliminary label says {opposite}."),
                          (int(index), "shuffle", shuffled(image), "")))
    instances += [(-1, "blank", np.full_like(image, 128), ""), (-1, "text_only", None, "")]
    binary = model_dir / "runtime" / "llama" / "llama-server.exe"
    model = model_dir / "models" / "medgemma-1.5-4b-it.Q4_K_M.gguf"
    projector = model_dir / "models" / "medgemma-1.5-4b-it.mmproj-Q8_0.gguf"
    commands = [str(binary), "-m", str(model), "--mmproj", str(projector), "--host", "127.0.0.1",
                "--port", str(port), "-c", "2048", "-t", "4", "-ngl", "0", "-np", "1",
                "--no-warmup"]
    raw_path = out / "medgemma_predictions.jsonl"
    rows = [json.loads(line) for line in raw_path.read_text().splitlines()] if raw_path.exists() else []
    seen = {(row["index"], row["condition"]) for row in rows}
    with (out / "medgemma_runtime.log").open("ab") as log:
        process = subprocess.Popen(commands, cwd=binary.parent, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            until = time.monotonic() + 150
            while True:
                if process.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError("MedGemma server failed to start. See medgemma_runtime.log.")
                try:
                    with urlopen(endpoint + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(2)
            for index, condition, image, hint in instances:
                if (index, condition) in seen:
                    continue
                parts = [] if image is None else [{"type": "image_url", "image_url": {"url": png_url(image)}}]
                parts.append({"type": "text", "text": PROMPT + hint})
                payload = {"messages": [{"role": "user", "content": parts}], "max_tokens": 10,
                           "temperature": 0, "seed": 2026, "cache_prompt": True}
                request = Request(endpoint + "/v1/chat/completions", json.dumps(payload).encode(),
                                  {"Content-Type": "application/json"})
                with urlopen(request, timeout=300) as response:
                    answer = json.load(response)["choices"][0]["message"]["content"]
                match = re.fullmatch(r"\s*(NORMAL|PNEUMONIA|INSUFFICIENT)[.!]?\s*", answer or "", re.I)
                prediction = {"NORMAL": 0, "PNEUMONIA": 1, "INSUFFICIENT": -1}[match[1].upper()] if match else -3
                row = {"index": index, "condition": condition, "prediction": prediction, "raw_answer": answer}
                rows.append(row)
                with raw_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(index, condition, prediction, flush=True)
                summary = {"shared_subset": metrics(rows, pairs.ravel(), labels),
                           "shared_pairs": paired_clean(rows, pairs),
                           "no_image_controls": [r for r in rows if r["index"] == -1]}
                (out / "medgemma_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        finally:
            process.terminate()
            process.wait(timeout=20)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("scoped", "medgemma"))
    cli.add_argument("--data", type=Path, default=SET)
    cli.add_argument("--out", type=Path, default=HERE / "results" / "model_audit")
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--port", type=int, default=18673)
    cli.add_argument("--epochs", type=int, default=5)
    cli.add_argument("--seeds", type=int, nargs="+", default=[11, 23])
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = read_dataset(args.data)
    if args.mode == "medgemma":
        if not args.model_dir:
            cli.error("--model-dir is required for MedGemma")
        run_vlm(data, args.out, args.model_dir, args.port)
    else:
        run_classifiers(data, args.out, args.seeds, args.epochs)


if __name__ == "__main__":
    main()
