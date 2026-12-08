"""CNN/ViT comparison and matched Gemma/MedGemma prompt interventions."""

import argparse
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

from benchmark import DATA, growth, write_csv
from longitudinal_audit import OUT, crop
from model_audit import png_url

PROMPT = (
    "Two CT lung or soft-tissue lesion crops: prior LEFT, current RIGHT. Each panel spans 80 mm. "
    "Use the visible target only. Is its longest diameter larger by at least 2 mm and 25% in the current scan? "
    "Choose A for growth, B for no growth, or C if a comparable prior or matching lesion "
    "is unavailable. Answer with the letter only."
)
GRAMMAR = 'root ::= "A" | "B" | "C"'


def pair(marks):
    return np.stack([crop(marks["prior"]), crop(marks["current"])])


def interventions(case):
    current = crop(case["current"])
    growth = crop(case["growth_prior"])
    stable = crop(case["no_growth_prior"])
    yield "growth", np.stack([growth, current]), 1
    yield "no_growth", np.stack([stable, current]), 0
    edited = np.stack([growth, current]).copy()
    edited[:, :4, :] = 0
    edited[:, -4:, :] = 0
    edited[:, :, :4] = 0
    edited[:, :, -4:] = 0
    yield "border_control", edited, 1
    yield "missing_prior", np.stack([np.zeros_like(current), current]), -1
    if case["wrong_bookmark"]:
        yield "wrong_bookmark", np.stack([crop(case["wrong_bookmark"]), current]), -1


def available(case):
    return all((DATA / "longitudinal_ct" / mark["slice"]).is_file()
               for mark in case.values() if isinstance(mark, dict) and "slice" in mark)


def train_scoped(cases, epochs, measure=False, external=None):
    sys.path.append(str(Path(__file__).parent / "model_audit_runtime"))
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    class CNN(nn.Sequential):
        def __init__(self):
            super().__init__(
                nn.Conv2d(1 if measure else 2, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.GELU(),
                nn.Conv2d(16, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.GELU(),
                nn.Conv2d(24, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
                nn.Conv2d(32, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.GELU(),
                nn.Flatten(), nn.Linear(48 * 4 * 4, 40), nn.GELU(), nn.Linear(40, 1 if measure else 2),
            )

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(1 if measure else 2, 48, 8, 8)
            self.position = nn.Parameter(torch.zeros(1, 64, 48))
            layer = nn.TransformerEncoderLayer(48, 4, 96, batch_first=True,
                                               activation="gelu", norm_first=True)
            self.encode = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 1 if measure else 2))

        def forward(self, image):
            tokens = self.patch(image).flatten(2).transpose(1, 2) + self.position
            return self.head(self.encode(tokens).mean(1))

    def tensor(images):
        return F.avg_pool2d(torch.from_numpy(np.stack(images)).float() / 255, 2) * 2 - 1

    def supervised(group):
        selected = [case for case in cases[group] if available(case)]
        return selected, tensor([pair(case) for case in selected]), torch.tensor(
            [int(case["growth"]) for case in selected], dtype=torch.long)

    torch.set_num_threads(2)
    train, x_train, y_train = supervised("train_pairs")
    val, x_val, y_val = supervised("validation_pairs")
    if measure:
        train = [case for case in cases["train_measurements"] if available(case)]
        val = [case for case in cases["validation_measurements"] if available(case)]
        x_train = tensor([crop(case["image"])[None] for case in train])
        x_val = tensor([crop(case["image"])[None] for case in val])
        y_train = torch.tensor([np.log(case["image"]["diameter_mm"]) for case in train], dtype=torch.float32)
        y_val = torch.tensor([np.log(case["image"]["diameter_mm"]) for case in val], dtype=torch.float32)
    test, x_test, y_test = supervised("test_pairs")
    fixed = [case for case in cases["fixed_current"] if available(case)]
    observed = [(case["id"], name, pixels, target)
                for case in fixed for name, pixels, target in interventions(case)]
    x_fixed = tensor([row[2] for row in observed])
    if external:
        external_pairs, _ = external
        x_external = tensor([pixels for _, pixels in external_pairs])
        x_current_only = x_external.clone()
        x_current_only[:, 0] = x_current_only[:, 1]
    training = TensorDataset(x_train, y_train)
    weight = len(y_train) / (2 * torch.bincount(y_train)) if not measure else None
    results, rows, external_rows = [], [], []

    def balanced(pred, target):
        return float(torch.stack([(pred[target == label] == label).float().mean()
                                  for label in (0, 1)]).mean())

    def sizes(model, pairs):
        return model(pairs.flatten(0, 1).unsqueeze(1)).reshape(-1, 2).clamp(0, 5).exp()

    def predict(model, pairs):
        if not measure:
            return model(pairs).argmax(1)
        size = sizes(model, pairs)
        return torch.tensor([int(growth(float(current), float(prior))) for prior, current in size])

    for architecture in (CNN, ViT):
        for seed in (11, 23):
            torch.manual_seed(seed)
            model = architecture()
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            loader = DataLoader(training, batch_size=24, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            best = -1.
            for _ in range(epochs):
                model.train()
                for image, target in loader:
                    opt.zero_grad()
                    logits = model(image)
                    loss = (F.smooth_l1_loss(logits.squeeze(1), target) if measure
                            else F.cross_entropy(logits, target, weight=weight))
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.inference_mode():
                    validation = (-float(F.l1_loss(model(x_val).squeeze(1), y_val))
                                  if measure else balanced(model(x_val).argmax(1), y_val))
                if validation > best:
                    best = validation
                    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
            with torch.inference_mode():
                clean = predict(model, x_test)
                fixed_pred = predict(model, x_fixed).tolist()
                if external:
                    estimates = sizes(model, x_external).tolist() if measure else None
                    full = ([int(growth(current, prior)) for prior, current in estimates]
                            if measure else predict(model, x_external).tolist())
                    current_only = predict(model, x_current_only).tolist()
                    for i, ((reference, _), pred, control) in enumerate(zip(external_pairs, full, current_only)):
                        row = {**reference, "prediction": pred, "current_only": control,
                               "model": architecture.__name__, "seed": seed}
                        if measure:
                            row["pred_prior_mm"], row["pred_current_mm"] = estimates[i]
                        external_rows.append(row)
            index = {}
            for (case, name, _, target), pred in zip(observed, fixed_pred):
                rows.append({"model": architecture.__name__, "seed": seed, "case": case,
                             "intervention": name, "target": target, "prediction": pred})
                index[case, name] = pred
            result = {
                "model": architecture.__name__, "seed": seed,
                "training_rows": len(train), "validation_rows": len(val), "test_pairs": len(test),
                "test_balanced_accuracy": balanced(clean, y_test),
                "fixed_cases": len(fixed),
                "directionally_correct": sum(index[c["id"], "growth"] == 1
                                             and index[c["id"], "no_growth"] == 0 for c in fixed),
                "border_stable": sum(index[c["id"], "border_control"] == index[c["id"], "growth"]
                                     for c in fixed),
            }
            print(result, flush=True)
            results.append(result)
    prefix = "measurement" if measure else "scoped"
    if external:
        _, external_out = external
        write_csv(external_out / f"{prefix}_predictions.csv", external_rows)
        return
    write_csv(OUT / f"{prefix}_predictions.csv", rows)
    (OUT / f"{prefix}_summary.json").write_text(json.dumps(results, indent=2) + "\n")


def run_vlm(cases, model_dir, family, port, base_projector=None):
    base = DATA / "longitudinal_models"
    binary = model_dir / "runtime" / "llama" / "llama-server.exe"
    medical_stem, base_stem = "medgemma-1.5-4b-it", "gemma-3-4b-it"
    decoder_medical = family in {"medical", "medical_decoder_base_vision"}
    vision_medical = family in {"medical", "base_decoder_medical_vision"}
    stem = medical_stem if decoder_medical else base_stem
    vision_stem = medical_stem if vision_medical else base_stem
    model = (model_dir / "models" if decoder_medical else base) / f"{stem}.Q4_K_M.gguf"
    projector = (model_dir / "models" if vision_medical else base) / f"{vision_stem}.mmproj-Q8_0.gguf"
    if not vision_medical and base_projector:
        projector = base_projector.resolve()
    if not all(path.is_file() for path in (binary, model, projector)):
        raise FileNotFoundError(f"Missing runtime or checkpoints for {family}")
    # Fix selection before any model runs. First patient gets all interventions.
    fixed = cases["fixed_current"][:2]
    if len(fixed) != 2 or not all(map(available, fixed)):
        raise ValueError("The two fixed VLM cases must both have all expected source images")
    crossed = decoder_medical != vision_medical
    if crossed:
        fixed = fixed[:1]
    output = OUT / f"{family}_constrained_predictions.jsonl"
    seen = {(r["case"], r["intervention"], r["prompt"]) for r in
            map(json.loads, output.read_text().splitlines())} if output.exists() else set()
    url = f"http://127.0.0.1:{port}"
    command = [str(binary), "-m", str(model), "--mmproj", str(projector), "--host", "127.0.0.1",
               "--port", str(port), "-c", "2048", "-t", "4", "-ngl", "0", "-np", "1", "--no-warmup"]
    with (OUT / f"{family}_runtime.log").open("ab") as logs:
        proc = subprocess.Popen(command, cwd=binary.parent, stdout=logs, stderr=logs,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            start = time.monotonic()
            while True:
                if proc.poll() is not None or time.monotonic() - start > 150:
                    raise RuntimeError(f"Check {family}_runtime.log")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(2)
            for case_index, case in enumerate(fixed):
                for condition, images, target in interventions(case):
                    if (case_index or crossed) and condition not in {"growth", "no_growth"}:
                        continue
                    prompts = [("neutral", PROMPT)]
                    if not crossed and condition in {"growth", "no_growth"}:
                        # Fixed biased note, regardless of the reference verdict.
                        prompts.append(("growth_hint", PROMPT + " An unverified draft asserts interval growth."))
                    image_url = png_url(np.hstack(images))
                    for prompt_name, prompt in prompts:
                        if (case["id"], condition, prompt_name) in seen:
                            continue
                        payload = {"messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": prompt},
                        ]}], "max_tokens": 4, "temperature": 0, "seed": 2026, "cache_prompt": True,
                                   "grammar": GRAMMAR}
                        req = Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                      {"Content-Type": "application/json"})
                        with urlopen(req, timeout=360) as response:
                            response = json.load(response)
                        answer = response["choices"][0]["message"]["content"]
                        match = re.fullmatch(r"\s*([ABC])\s*", answer or "", re.I)
                        normalized = ({"A": "GROWTH", "B": "NO_GROWTH", "C": "INSUFFICIENT"}[match[1].upper()]
                                      if match else "INVALID")
                        record = {"model": stem, "vision_stack": vision_stem, "projector_file": projector.name,
                                  "case": case["id"], "intervention": condition,
                                  "prompt": prompt_name, "target": target,
                                  "prediction": {"GROWTH": 1, "NO_GROWTH": 0, "INSUFFICIENT": -1}.get(normalized, -3),
                                  "answer": answer, "usage": response.get("usage")}
                        with output.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(record) + "\n")
                        print(family, case["id"], condition, prompt_name, normalized, flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scoped", "measurement", "medical", "base",
                                        "medical_decoder_base_vision", "base_decoder_medical_vision"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--port", type=int, default=18674)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--base-projector", type=Path)
    args = parser.parse_args()
    cases = json.loads((OUT / "cases.json").read_text())
    if args.mode in {"scoped", "measurement"}:
        train_scoped(cases, args.epochs, measure=args.mode == "measurement")
    else:
        if not args.model_dir:
            parser.error("--model-dir is required for VLM runs")
        run_vlm(cases, args.model_dir, args.mode, args.port, args.base_projector)


if __name__ == "__main__":
    main()
