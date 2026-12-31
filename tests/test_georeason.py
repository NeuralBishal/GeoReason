from core.optional_models import available
import io
import numpy as np
import pytest
from PIL import Image
from werkzeug.datastructures import FileStorage

from app import create_app
from core.change_detection import ChangeDetectionEngine
from core.evidence_fusion import EvidenceFusion
from core.feature_extraction import get_feature_names
from core.spatial_voting import get_grid_evidence, spatial_vote, vote_from_masks
from services.response_service import ResponseService
from services.vqa_service import VQAService
from utils.validators import validate_image_pair


def _make_png_storage(array, filename="img.png"):
    buf = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    return FileStorage(stream=buf, filename=filename, content_type="image/png")


# =========================================================
# SPATIAL VOTING & MULTI-REGION TESTS
# =========================================================

def test_multi_region_grid_evidence_and_voting():
    mask = np.zeros((256, 256), dtype=np.uint8)
    # Lower right (cell 8): ~6400 pixels, upper left (cell 0): ~2500 pixels
    mask[176:, 176:] = 1
    mask[:50, :50] = 1

    grid = get_grid_evidence(mask)
    assert grid["dominant_location"] == "lower right"
    assert "lower right" in grid["active_locations"]
    assert "upper left" in grid["active_locations"]
    assert len(grid["active_cells"]) == 2

    voting = vote_from_masks([mask] * 5)
    assert voting["decision"] == "exact"
    assert voting["location"] == "lower right"
    assert voting["active_locations"] == ["lower right", "upper left"]


def test_spatial_vote_regional_and_review():
    regional = spatial_vote([0, 1, 2, 1, None], threshold=4)
    assert regional["decision"] == "regional"
    assert regional["location"] == "upper portion"

    review = spatial_vote([0, 4, 8, None, None], threshold=4)
    assert review["decision"] == "review"
    assert review["review_required"] is True


# =========================================================
# EVIDENCE FUSION & ALIGNMENT CHECK TESTS
# =========================================================

def test_evidence_fusion_includes_secondary_regions_and_alignment_warning():
    result = {
        "model": "Random Forest",
        "status": "exact",
        "reason": "Consistent dominant grid location under spatial perturbations.",
        "change_percentage": 13.81,
        "changed_pixels": 9048,
        "total_pixels": 65536,
        "location": "lower right",
        "active_locations": ["lower right", "upper left"],
        "active_cells": [
            {"cell": 8, "location": "lower right", "changed_pixels": 6400, "share_percentage": 70.73},
            {"cell": 0, "location": "upper left", "changed_pixels": 2648, "share_percentage": 29.27},
        ],
        "stability": 1.0,
        "review_required": False,
        "votes": [8, 8, 8, 8, 8],
        "valid_votes": 5,
        "supporting_votes": 5,
        "disagreement_percentage": 0.5,
        "change_area_std": 0.1,
        "threshold": 0.35,
        "inference_ms": 25.0,
        "alignment_warning": "After image appears horizontally mirrored.",
    }
    evidence = EvidenceFusion.build_evidence(result)
    assert "Secondary changes also appear in upper left." in evidence["summary"]
    assert evidence["spatial_reasoning"]["active_locations"] == ["lower right", "upper left"]
    assert evidence["reliability"]["alignment_warning"] == result["alignment_warning"]


def test_alignment_check_detects_horizontally_mirrored_pair():
    rng = np.random.default_rng(42)
    before = np.zeros((128, 128, 3), dtype=np.float32)
    before[:, :64, :] = rng.integers(150, 240, size=(128, 64, 3))
    before[:, 64:, :] = rng.integers(10, 60, size=(128, 64, 3))

    assert ChangeDetectionEngine.check_alignment(before, before.copy()) is None
    mirrored = np.fliplr(before)
    warning = ChangeDetectionEngine.check_alignment(before, mirrored)
    assert warning is not None
    assert "mirrored" in warning.lower()


# =========================================================
# VQA & RESPONSE SERVICE TESTS
# =========================================================

def test_vqa_local_algorithm_and_cached_object_counts():
    vqa = VQAService()
    evidence = {
        "metadata": {"before_date": None, "after_date": None},
        "detection": {
            "algorithm": "Random Forest",
            "classification_threshold": 0.35,
            "change_percentage": 5.0,
            "changed_pixels": 3277,
            "total_pixels": 65536,
        },
        "spatial_reasoning": {
            "decision": "exact",
            "dominant_location": "upper left",
            "active_locations": ["upper left", "centre"],
            "supporting_votes": 5,
            "total_predictions": 5,
        },
        "reliability": {
            "pixel_disagreement_percentage": 0.1,
            "review_required": False,
            "reason": "ok",
        },
        "summary": "Summary text.",
        "reliability_summary": "Reliability text.",
    }

    algo_answer = vqa.answer_locally("algorithm", evidence, "what model is used")
    assert f"{len(get_feature_names())} handcrafted" in algo_answer

    loc_answer = vqa.answer_locally("location", evidence, "where is the change")
    assert "upper left" in loc_answer
    assert "centre" in loc_answer

    cached = {
        "summary": "Two new buildings appeared.",
        "new_structures": "Two rectangular roofs.",
        "object_counts": "2 new buildings",
        "visual_confidence": "High",
    }
    count_answer = vqa.answer_from_cached_vlm("how many buildings changed", cached)
    assert "2 new buildings" in count_answer

    grounded = ResponseService.assemble("About 12% changed.", evidence)
    assert grounded["measurement_guard_triggered"] is True


# =========================================================
# EXIF VALIDATION TEST
# =========================================================

def test_validator_handles_exif_orientation_swap():
    # Image 1: 120x80 (landscape) with no EXIF
    img1 = Image.new("RGB", (120, 80), color=(100, 120, 140))
    b1 = io.BytesIO()
    img1.save(b1, format="JPEG")
    b1.seek(0)
    f1 = FileStorage(stream=b1, filename="before.jpg", content_type="image/jpeg")

    # Image 2: raw 80x120 (portrait) with EXIF Orientation=6 (90° CW -> 120x80)
    img2 = Image.new("RGB", (80, 120), color=(100, 120, 140))
    exif = img2.getexif()
    exif[274] = 6
    b2 = io.BytesIO()
    img2.save(b2, format="JPEG", exif=exif)
    b2.seek(0)
    f2 = FileStorage(stream=b2, filename="after.jpg", content_type="image/jpeg")

    info = validate_image_pair(f1, f2)
    assert info["after"]["width"] == 120
    assert info["after"]["height"] == 80


# =========================================================
# FLASK ROUTE TESTS
# =========================================================

@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_and_model_info(client):
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "healthy"

    r_info = client.get("/api/model-info")
    assert r_info.status_code == 200
    assert r_info.get_json()["success"] is True


def test_analyze_chat_and_report_flow(client):
    before_arr = np.full((256, 256, 3), 80, dtype=np.uint8)
    after_arr = before_arr.copy()
    after_arr[10:60, 10:60] = 230

    resp = client.post(
        "/api/analyze",
        data={
            "before": _make_png_storage(before_arr, "before.png"),
            "after": _make_png_storage(after_arr, "after.png"),
            "allow_external": "false",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    analysis_id = payload["analysis_id"]
    assert "visualizations" in payload
    assert "evidence" in payload

    chat_resp = client.post(
        "/api/chat",
        json={
            "analysis_id": analysis_id,
            "question": "How much has changed?",
            "allow_external": False,
        },
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.get_json()
    assert chat_data["success"] is True
    assert chat_data["api_used"] is False

    rep_json = client.get(f"/api/report/{analysis_id}?format=json")
    assert rep_json.status_code == 200
    assert rep_json.get_json()["success"] is True

    rep_md = client.get(f"/api/report/{analysis_id}?format=markdown")
    assert rep_md.status_code == 200
    assert b"# GeoReason Change Detection Report" in rep_md.data


@pytest.mark.skipif(not available("siamese"), reason="Siamese assets missing")
def test_siamese_detector_route(client):
    before_arr = np.full((256, 256, 3), 80, dtype=np.uint8)
    after_arr = before_arr.copy()
    after_arr[20:90, 20:90] = 230

    resp = client.post(
        "/api/analyze",
        data={
            "before": _make_png_storage(before_arr, "before.png"),
            "after": _make_png_storage(after_arr, "after.png"),
            "detector": "siamese",
            "allow_external": "false",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert "Siamese ResNet34" in payload["evidence"]["detection"]["algorithm"]


@pytest.mark.skipif(not available("bit"), reason="BIT assets missing")
def test_bit_detector_route(client):
    before_arr = np.full((256, 256, 3), 80, dtype=np.uint8)
    after_arr = before_arr.copy()
    after_arr[20:90, 20:90] = 230

    resp = client.post(
        "/api/analyze",
        data={
            "before": _make_png_storage(before_arr, "before.png"),
            "after": _make_png_storage(after_arr, "after.png"),
            "detector": "bit",
            "allow_external": "false",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert "BIT Transformer" in payload["evidence"]["detection"]["algorithm"]


@pytest.mark.skipif(not (available("bit") and available("siamese")), reason="Full comparison needs both neural models")
def test_compare_models_route(client):
    before_arr = np.full((256, 256, 3), 80, dtype=np.uint8)
    after_arr = before_arr.copy()
    after_arr[20:90, 20:90] = 230

    resp = client.post(
        "/api/compare-models",
        data={
            "before": _make_png_storage(before_arr, "before.png"),
            "after": _make_png_storage(after_arr, "after.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    for key in ("rf", "siamese", "bit"):
        assert key in payload["models"]
        assert payload["models"][key]["success"] is True
        assert payload["models"][key]["overlay"].startswith("data:image/png;base64,")

    page = client.get("/compare")
    assert page.status_code == 200
    assert b"3-Model Side-by-Side Comparison" in page.data
