import json
import time

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision.models import resnet34

from config import Config
from core.change_detection import ChangeDetectionEngine
from core.perturbation import generate_perturbations
from core.spatial_voting import vote_from_masks


# =========================================================
# SIAMESE RESNET-34 ARCHITECTURE
# =========================================================

class _ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SiameseResNet34(nn.Module):
    """Siamese ResNet-34 change detector matching models/siamese_resnet34/siamese_resnet34.pt."""

    def __init__(self):
        super().__init__()
        backbone = resnet34(weights=None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.dec3 = _ConvBlock(256 + 1, 128)
        self.dec2 = _ConvBlock(128 + 128 + 1, 96)
        self.dec1 = _ConvBlock(96 + 64 + 1, 64)
        self.dec0 = _ConvBlock(64 + 64 + 1, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def _encode(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        return s0, s1, s2, s3

    @staticmethod
    def _pair_features(fa, fb):
        diff = torch.abs(fa - fb)
        cos_dist = (1.0 - F.cosine_similarity(fa, fb, dim=1)).unsqueeze(1)
        return torch.cat([diff, cos_dist], dim=1)

    def forward(self, before, after):
        a0, a1, a2, a3 = self._encode(before)
        b0, b1, b2, b3 = self._encode(after)

        d3 = self.dec3(self._pair_features(a3, b3))
        d2 = self.dec2(torch.cat([
            F.interpolate(d3, size=a2.shape[-2:], mode="bilinear", align_corners=False),
            self._pair_features(a2, b2),
        ], dim=1))
        d1 = self.dec1(torch.cat([
            F.interpolate(d2, size=a1.shape[-2:], mode="bilinear", align_corners=False),
            self._pair_features(a1, b1),
        ], dim=1))
        d0 = self.dec0(torch.cat([
            F.interpolate(d1, size=a0.shape[-2:], mode="bilinear", align_corners=False),
            self._pair_features(a0, b0),
        ], dim=1))
        logits = self.head(d0)
        return F.interpolate(logits, size=before.shape[-2:], mode="bilinear", align_corners=False)


# =========================================================
# SIAMESE RESNET-34 DETECTION ENGINE
# =========================================================

class SiameseDetectionEngine:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.metadata = None
        self.threshold = 0.45
        self.sigma = 0.5
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.load_model()

    def load_model(self):
        if not Config.SIAMESE_MODEL_PATH.exists():
            raise FileNotFoundError("Siamese ResNet34 weights not found.")

        if Config.SIAMESE_CONFIG_PATH.exists():
            with Config.SIAMESE_CONFIG_PATH.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.threshold = float(self.metadata.get("change_threshold", 0.45))
            self.sigma = float(self.metadata.get("blend_sigma", 0.5))
        else:
            self.metadata = {
                "model_name": "Siamese ResNet34",
                "dataset": "LEVIR-MCI",
                "change_threshold": self.threshold,
            }

        model = SiameseResNet34()
        state = torch.load(Config.SIAMESE_MODEL_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model

    def _to_tensor(self, image):
        tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float().unsqueeze(0).to(self.device) / 255.0
        return (tensor - self.mean) / self.std

    @torch.inference_mode()
    def predict(self, before, after):
        start = time.perf_counter()

        t_before = self._to_tensor(before)
        t_after = self._to_tensor(after)
        logits = self.model(t_before, t_after)
        prob_map = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

        if self.sigma > 0:
            prob_map = gaussian_filter(prob_map, sigma=self.sigma)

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
        t_before = self._to_tensor(before).expand(len(images), -1, -1, -1)
        t_after = torch.cat([self._to_tensor(img) for img in images], dim=0)
        logits = self.model(t_before, t_after)
        prob_maps = torch.sigmoid(logits)[:, 0].float().cpu().numpy()

        results = []
        for prob_map in prob_maps:
            if self.sigma > 0:
                prob_map = gaussian_filter(prob_map, sigma=self.sigma)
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
            "model": self.metadata.get("model_name", "Siamese ResNet34"),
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
def get_siamese_engine():
    return SiameseDetectionEngine()
