import json
import sys
import time

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from config import BASE_DIR, Config
from core.change_detection import ChangeDetectionEngine
from core.perturbation import generate_perturbations
from core.spatial_voting import vote_from_masks


# =========================================================
# BIT TRANSFORMER DETECTION ENGINE
# =========================================================

class BITDetectionEngine:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.metadata = None
        self.threshold = 0.45
        self.load_model()

    def load_model(self):
        bit_repo = BASE_DIR / "BIT_CD"
        if not (bit_repo / "models" / "networks.py").exists():
            raise FileNotFoundError(
                "BIT_CD repository not found. Expected BIT_CD/models/networks.py."
            )

        if str(bit_repo.resolve()) not in sys.path:
            sys.path.insert(0, str(bit_repo.resolve()))

        from models.networks import define_G

        fine_tuned_ckpt = Config.BIT_MODEL_DIR / "best_ckpt_levir_mci.pt"
        ckpt_path = fine_tuned_ckpt if fine_tuned_ckpt.exists() else Config.BIT_CHECKPOINT_PATH
        if not ckpt_path.exists():
            raise FileNotFoundError(f"BIT checkpoint not found at {ckpt_path}.")

        if Config.BIT_CONFIG_PATH.exists():
            with Config.BIT_CONFIG_PATH.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.threshold = float(self.metadata.get("change_threshold", 0.45))
        else:
            self.metadata = {
                "model_name": "BIT Transformer (LEVIR-CD)",
                "dataset": "LEVIR-CD",
                "change_threshold": self.threshold,
            }

        bit_args = SimpleNamespace(
            net_G="base_transformer_pos_s4_dd8_dedim8",
            gpu_ids=[],
        )
        net_g = define_G(args=bit_args, gpu_ids=[])
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_G_state_dict" not in checkpoint:
            raise KeyError("Expected 'model_G_state_dict' in BIT checkpoint.")

        net_g.load_state_dict(checkpoint["model_G_state_dict"], strict=True)
        net_g.to(self.device)
        net_g.eval()
        for param in net_g.parameters():
            param.requires_grad_(False)
        self.model = net_g

    def _to_tensor(self, image):
        tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float().unsqueeze(0).to(self.device)
        tensor = (tensor / 255.0 - 0.5) / 0.5
        return tensor

    @torch.inference_mode()
    def predict(self, before, after):
        start = time.perf_counter()

        img_a = self._to_tensor(before)
        img_b = self._to_tensor(after)
        logits = self.model(img_a, img_b)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        prob_map = torch.softmax(logits, dim=1)[0, 1].float().cpu().numpy()
        binary_mask = (prob_map >= self.threshold).astype(np.uint8)

        changed_pixels = int(binary_mask.sum())
        total_pixels = int(binary_mask.size)
        change_percentage = float(100 * changed_pixels / total_pixels)
        elapsed = time.perf_counter() - start

        return {
            "mask": binary_mask,
            "probability_map": prob_map,
            "changed_pixels": changed_pixels,
            "total_pixels": total_pixels,
            "change_percentage": change_percentage,
            "threshold": self.threshold,
            "inference_ms": elapsed * 1000,
        }

    @torch.inference_mode()
    def predict_batch(self, before, images):
        img_a = self._to_tensor(before).expand(len(images), -1, -1, -1)
        img_b = torch.cat([self._to_tensor(img) for img in images], dim=0)
        logits = self.model(img_a, img_b)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        prob_maps = torch.softmax(logits, dim=1)[:, 1].float().cpu().numpy()
        results = []
        for prob_map in prob_maps:
            binary_mask = (prob_map >= self.threshold).astype(np.uint8)
            changed_pixels = int(binary_mask.sum())
            total_pixels = int(binary_mask.size)
            results.append({
                "mask": binary_mask,
                "probability_map": prob_map,
                "changed_pixels": changed_pixels,
                "total_pixels": total_pixels,
                "change_percentage": float(100 * changed_pixels / total_pixels),
                "threshold": self.threshold,
            })
        return results

    def analyze(self, before, after):
        start = time.perf_counter()
        variants = generate_perturbations(after, shift=Config.PERTURBATION_SHIFT)

        names = list(variants.keys())
        images = [variants[n] for n in names]
        batch_preds = self.predict_batch(before, images)
        predictions = dict(zip(names, batch_preds))
        masks = [item["mask"] for item in batch_preds]

        original = predictions["original"]
        voting = vote_from_masks(masks)
        mask_stack = np.stack(masks, axis=0)
        agreement_map = mask_stack.mean(axis=0).astype(np.float32)
        disagreement_percentage = float(((agreement_map > 0) & (agreement_map < 1)).mean() * 100)

        alignment_warning = ChangeDetectionEngine.check_alignment(before, after)
        areas = voting["change_areas"]
        minimum_area = Config.MIN_CHANGE_AREA * 100
        maximum_area = Config.MAX_CHANGE_AREA * 100

        if all(area < minimum_area for area in areas):
            status = "no_significant_change"
            reason = "All five predictions fall below the minimum change reporting threshold."
        elif voting["decision"] == "review":
            status = "review"
            if all(area > maximum_area for area in areas):
                reason = (
                    "Widespread change detected. "
                    "A single dominant location may be insufficient to describe this scene."
                )
            else:
                reason = voting["reason"]
        else:
            status = voting["decision"]
            reason = voting["reason"]

        elapsed = time.perf_counter() - start
        return {
            "model": self.metadata.get("model_name", "BIT Transformer"),
            "status": status,
            "reason": reason,
            "change_percentage": original["change_percentage"],
            "changed_pixels": original["changed_pixels"],
            "total_pixels": original["total_pixels"],
            "threshold": self.threshold,
            "mask": original["mask"],
            "probability_map": original["probability_map"],
            "agreement_map": agreement_map,
            "disagreement_percentage": disagreement_percentage,
            "location": voting["location"],
            "stability": voting["stability"] if status in ("exact", "regional") else None,
            "review_required": status == "review",
            "votes": voting["votes"],
            "valid_votes": voting["valid_votes"],
            "supporting_votes": voting["supporting_votes"],
            "mean_change_percentage": voting["mean_change_percentage"],
            "change_area_std": voting["change_area_std"],
            "grid_evidence": voting["grid_evidence"][0],
            "active_cells": voting.get("active_cells", []),
            "active_locations": voting.get("active_locations", []),
            "alignment_warning": alignment_warning,
            "perturbation_areas": {
                name: item["change_percentage"]
                for name, item in predictions.items()
            },
            "inference_ms": elapsed * 1000,
        }


@lru_cache(maxsize=1)
def get_bit_engine():
    return BITDetectionEngine()
