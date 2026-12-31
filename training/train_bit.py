"""Fine-tune BIT Transformer on a 6,000 / 2,000 / 2,000 LEVIR-MCI split.

Leaves the existing Random Forest (models/random_forest.joblib) and
Siamese ResNet34 (models/siamese_resnet34/) completely untouched.
"""

import argparse
import json
import random
import sys
import time
import zipfile

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import BASE_DIR, Config


LEVIR_MCI_URL = (
    "https://huggingface.co/datasets/lcybuaa/LEVIR-MCI/resolve/main/LEVIR-MCI-dataset.zip"
)
ZIP_CACHE_PATH = Config.RAW_DATA_DIR / "LEVIR-MCI-dataset.zip"
FULL_DATASET_DIR = Config.RAW_DATA_DIR / "LEVIR-MCI-full"
SPLIT_MANIFEST_PATH = Config.BIT_MODEL_DIR / "levir_mci_6k_2k_2k_splits.json"
OUTPUT_CKPT_PATH = Config.BIT_MODEL_DIR / "best_ckpt_levir_mci.pt"


def download_levir_mci_zip():
    """Download LEVIR-MCI-dataset.zip with resume support if not already cached."""
    Config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_CACHE_PATH.exists() and ZIP_CACHE_PATH.stat().st_size > 2_500_000_000:
        print(f"Using cached dataset zip: {ZIP_CACHE_PATH}")
        return

    existing = ZIP_CACHE_PATH.stat().st_size if ZIP_CACHE_PATH.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    print(f"Downloading LEVIR-MCI-dataset.zip (resuming from {existing:,} bytes)...")

    with requests.get(LEVIR_MCI_URL, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) + existing
        mode = "ab" if resp.status_code == 206 else "wb"
        with ZIP_CACHE_PATH.open(mode) as f, tqdm(
            total=total, initial=existing, unit="B", unit_scale=True
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def prepare_6k_2k_2k_splits(seed=22, train_n=6000, val_n=2000, test_n=2000):
    """Extract and create disjoint 6,000 / 2,000 / 2,000 train/val/test splits."""
    if SPLIT_MANIFEST_PATH.exists() and FULL_DATASET_DIR.exists():
        with SPLIT_MANIFEST_PATH.open("r", encoding="utf-8") as f:
            splits = json.load(f)
        if splits.get("train") and splits.get("val") and splits.get("test"):
            print(
                f"Loaded existing split manifest: "
                f"{len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}."
            )
            return splits

    download_levir_mci_zip()
    FULL_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_CACHE_PATH, "r") as zf:
        members = zf.namelist()
        a_map = {}
        b_map = {}
        l_map = {}
        for m in members:
            if not m.endswith(".png"):
                continue
            parts = Path(m).parts
            if len(parts) < 2:
                continue
            parent, fname = parts[-2], parts[-1]
            if parent == "A":
                a_map[fname] = m
            elif parent == "B":
                b_map[fname] = m
            elif parent == "label":
                l_map[fname] = m

        common = sorted(set(a_map) & set(b_map) & set(l_map))
        valid_pairs = []
        print(f"Verifying zip entries across {len(common)} pairs...")
        for pair_name in tqdm(common):
            try:
                zf.read(a_map[pair_name])
                zf.read(b_map[pair_name])
                zf.read(l_map[pair_name])
                valid_pairs.append(pair_name)
            except Exception:
                continue

        print(f"Found {len(valid_pairs)} intact pairs (skipped {len(common) - len(valid_pairs)} corrupted).")

        total_needed = train_n + val_n + test_n
        if len(valid_pairs) >= total_needed:
            n_train, n_val, n_test = train_n, val_n, test_n
        else:
            # Keep 60% / 20% / 20% split ratio on all available intact pairs
            n_train = int(len(valid_pairs) * 0.6)
            n_val = int(len(valid_pairs) * 0.2)
            n_test = len(valid_pairs) - n_train - n_val

        rng = random.Random(seed)
        rng.shuffle(valid_pairs)
        selected = valid_pairs[:n_train + n_val + n_test]

        splits = {
            "train": selected[:n_train],
            "val": selected[n_train:n_train + n_val],
            "test": selected[n_train + n_val:n_train + n_val + n_test],
        }

        assert not (set(splits["train"]) & set(splits["val"]))
        assert not (set(splits["train"]) & set(splits["test"]))
        assert not (set(splits["val"]) & set(splits["test"]))

        for sub in ("A", "B", "label"):
            (FULL_DATASET_DIR / sub).mkdir(parents=True, exist_ok=True)

        print(f"Extracting {len(selected)} pairs ({len(selected) * 3} PNGs)...")
        for pair_name in tqdm(selected):
            targets = [
                (a_map[pair_name], FULL_DATASET_DIR / "A" / f"A_{pair_name}"),
                (b_map[pair_name], FULL_DATASET_DIR / "B" / f"B_{pair_name}"),
                (l_map[pair_name], FULL_DATASET_DIR / "label" / f"label_{pair_name}"),
            ]
            for src, dst in targets:
                if not dst.exists():
                    dst.write_bytes(zf.read(src))

    Config.BIT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with SPLIT_MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    return splits


class LevirMCIDataset(Dataset):

    def __init__(self, pair_names, augment=False):
        self.pair_names = pair_names
        self.augment = augment

    def __len__(self):
        return len(self.pair_names)

    def __getitem__(self, idx):
        name = self.pair_names[idx]
        a = np.array(Image.open(FULL_DATASET_DIR / "A" / f"A_{name}").convert("RGB"))
        b = np.array(Image.open(FULL_DATASET_DIR / "B" / f"B_{name}").convert("RGB"))
        m = (np.array(Image.open(FULL_DATASET_DIR / "label" / f"label_{name}").convert("L")) > 0).astype(np.int64)

        if self.augment:
            if random.random() < 0.5:
                a, b, m = np.fliplr(a), np.fliplr(b), np.fliplr(m)
            if random.random() < 0.5:
                a, b, m = np.flipud(a), np.flipud(b), np.flipud(m)
            k = random.randint(0, 3)
            if k:
                a, b, m = np.rot90(a, k), np.rot90(b, k), np.rot90(m, k)
            if random.random() < 0.4:
                scale = random.uniform(0.85, 1.15)
                b = np.clip(b.astype(np.float32) * scale, 0, 255).astype(np.uint8)

        ta = (torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float() / 255.0 - 0.5) / 0.5
        tb = (torch.from_numpy(np.ascontiguousarray(b.transpose(2, 0, 1))).float() / 255.0 - 0.5) / 0.5
        tm = torch.from_numpy(np.ascontiguousarray(m)).long()
        return ta, tb, tm


@torch.inference_mode()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    tp = fp = fn = 0
    for ta, tb, tm in loader:
        ta, tb = ta.to(device, non_blocking=True), tb.to(device, non_blocking=True)
        logits = model(ta, tb)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = probs >= threshold
        gt = tm.numpy().astype(bool)
        tp += int((preds & gt).sum())
        fp += int((preds & ~gt).sum())
        fn += int((~preds & gt).sum())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    iou = tp / max(1, tp + fp + fn)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def train_bit(epochs=18, batch_size=8, lr=1e-4, patience=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training BIT on device:", device)

    bit_repo = BASE_DIR / "BIT_CD"
    if str(bit_repo.resolve()) not in sys.path:
        sys.path.insert(0, str(bit_repo.resolve()))
    from models.networks import define_G

    splits = prepare_6k_2k_2k_splits()

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 2,
    }

    train_loader = DataLoader(
        LevirMCIDataset(splits["train"], augment=True),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        LevirMCIDataset(splits["val"], augment=False),
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        LevirMCIDataset(splits["test"], augment=False),
        shuffle=False,
        **loader_kwargs,
    )

    bit_args = SimpleNamespace(net_G="base_transformer_pos_s4_dd8_dedim8", gpu_ids=[])
    model = define_G(args=bit_args, gpu_ids=[])

    if not Config.BIT_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Pretrained checkpoint missing: {Config.BIT_CHECKPOINT_PATH}")

    ckpt = torch.load(Config.BIT_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_G_state_dict"], strict=True)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_f1 = -1.0
    no_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for ta, tb, tm in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            ta = ta.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            tm = tm.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(ta, tb)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                loss = criterion(logits, tm)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, threshold=0.5)
        avg_loss = running_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch}: loss={avg_loss:.4f} | "
            f"val_F1={val_metrics['f1']:.4f} val_IoU={val_metrics['iou']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            no_improve = 0
            torch.save({"model_G_state_dict": model.state_dict()}, OUTPUT_CKPT_PATH)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Load best checkpoint, tune threshold on val, evaluate on test
    best_ckpt = torch.load(OUTPUT_CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_G_state_dict"], strict=True)
    model.to(device)

    best_th = 0.5
    best_th_f1 = -1.0
    for th in (0.35, 0.40, 0.45, 0.50, 0.55):
        m = evaluate(model, val_loader, device, threshold=th)
        if m["f1"] > best_th_f1:
            best_th_f1 = m["f1"]
            best_th = th

    test_metrics = evaluate(model, test_loader, device, threshold=best_th)
    total_time = round(time.perf_counter() - start_time, 2)

    config_payload = {
        "model_name": "BIT Transformer (LEVIR-MCI Fine-Tuned)",
        "dataset": "LEVIR-MCI (6000/2000/2000)",
        "checkpoint_file": OUTPUT_CKPT_PATH.name,
        "change_threshold": best_th,
        "training_pairs": len(splits["train"]),
        "validation_pairs": len(splits["val"]),
        "test_pairs": len(splits["test"]),
        "training_time_seconds": total_time,
        "validation_best_f1": round(best_th_f1, 4),
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
    }
    with Config.BIT_CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=4)

    print("BIT fine-tuning complete:", json.dumps(config_payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BIT on 6k/2k/2k LEVIR-MCI")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    train_bit(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience)
