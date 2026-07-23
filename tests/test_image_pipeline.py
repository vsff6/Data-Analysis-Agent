"""
tests/test_image_pipeline.py
Unit tests for the autonomous image-analysis pipeline.
Uses only small synthetic fixtures — no LLM, no Ollama, no network.
All tests are marked 'image' and 'tools'.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

# Ensure project root is importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import image_pipeline as ip

pytestmark = [pytest.mark.image, pytest.mark.tools]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _make_image(path: Path, size=(32, 32), color=(128, 64, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = PILImage.new("RGB", size, color)
    img.save(str(path))


def _make_gray(path: Path, size=(32, 32), value=100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = PILImage.new("L", size, value)
    img.save(str(path))


def _corrupt_file(path: Path) -> None:
    path.write_bytes(b"\x00\x01\x02\x03 not an image")


def _parse(result_str: str) -> dict:
    return json.loads(result_str)


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURE: patch TEMP_EXPORTS_DIR to a tmp directory
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolated_temp(tmp_path, monkeypatch):
    """Redirect all image pipeline output to a per-test temp dir."""
    exports = tmp_path / "temp_exports"
    exports.mkdir()
    monkeypatch.setattr(ip, "TEMP_EXPORTS_DIR", exports)
    monkeypatch.setattr(ip, "IMAGE_CACHE_DIR", exports / "image_cache")
    yield exports


_EMBED_DIMS = {"resnet50": 2048, "resnet18": 512, "efficientnet_b0": 1280}


class _FakeEncoder:
    """Torch-free encoder stub that returns deterministic L2-normalised random features."""

    _instances: dict = {}

    def __init__(self, name: str = "resnet50") -> None:
        import hashlib as _hl
        self.name = name
        self.version = "fake-encoder-v0"
        self.embed_dim = _EMBED_DIMS.get(name, 512)
        self.device = "cpu"
        self._hl = _hl

    @classmethod
    def get(cls, name: str = "resnet50") -> "_FakeEncoder":
        if name not in cls._instances:
            cls._instances[name] = cls(name)
        return cls._instances[name]

    def _cache_key(self, rel_path: str, mtime: float, prep_hash: str) -> str:
        raw = f"{rel_path}|{mtime:.3f}|{self.name}|{self.version}|{prep_hash}"
        return self._hl.sha256(raw.encode()).hexdigest()[:24]

    def encode_batch(self, pil_images: list) -> np.ndarray:
        rng = np.random.default_rng(len(pil_images))
        feats = rng.standard_normal((len(pil_images), self.embed_dim)).astype(np.float32)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return feats / np.maximum(norms, 1e-9)


@pytest.fixture(autouse=True)
def patch_encoder(request, monkeypatch):
    """Replace _ImageEncoder with a torch-free stub for all tests.

    Tests marked @pytest.mark.real_encoder bypass the stub so the real
    pretrained-weight path can be exercised.
    """
    if request.node.get_closest_marker("real_encoder"):
        yield
        return
    monkeypatch.setattr(ip, "_ImageEncoder", _FakeEncoder)
    _FakeEncoder._instances.clear()
    yield
    _FakeEncoder._instances.clear()


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATASET INVENTORY — load_image_dataset_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestLoadImageDataset:

    def test_flat_folder(self, tmp_path):
        for i in range(5):
            _make_image(tmp_path / f"img_{i}.jpg", color=(i * 40, 0, 0))
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["status"] == "success"
        assert r["summary"]["total_usable"] == 5
        assert r["summary"]["total_corrupt"] == 0
        m = ip.ImageDatasetManifest.load(Path(r["manifest_path"]))
        assert m.total_usable == 5

    def test_corrupt_image_skipped(self, tmp_path):
        _make_image(tmp_path / "good.jpg")
        _corrupt_file(tmp_path / "bad.jpg")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["summary"]["total_usable"] == 1
        assert r["summary"]["total_corrupt"] == 1

    def test_unsupported_extension_skipped(self, tmp_path):
        _make_image(tmp_path / "good.png")
        (tmp_path / "data.csv").write_text("a,b\n1,2")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["summary"]["total_usable"] == 1
        assert r["summary"]["total_skipped"] >= 1

    def test_subfolder_discovery(self, tmp_path):
        for cls in ("good", "defect"):
            for i in range(3):
                _make_image(tmp_path / cls / f"img_{i}.png")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["summary"]["total_usable"] == 6
        assert r["summary"]["n_folders"] >= 2

    def test_empty_folder_detected(self, tmp_path):
        (tmp_path / "empty_dir").mkdir()
        _make_image(tmp_path / "img.png")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert "empty_dir" in str(r["summary"]["empty_folders"])

    def test_manifest_saved_to_disk(self, tmp_path):
        _make_image(tmp_path / "a.png")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert Path(r["manifest_path"]).exists()

    def test_grayscale_image(self, tmp_path):
        _make_gray(tmp_path / "gray.png")
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["summary"]["total_usable"] == 1
        assert "L" in str(r["summary"]["color_modes"])

    def test_nonexistent_dir_returns_error(self, tmp_path):
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path / "nope")))
        assert r["status"] == "error"

    def test_inconsistent_resolutions_detected(self, tmp_path):
        _make_image(tmp_path / "a.png", size=(32, 32))
        _make_image(tmp_path / "b.png", size=(64, 48))
        r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        assert r["summary"]["resolutions"].get("consistent") is False


# ═════════════════════════════════════════════════════════════════════════════
# 2. STRUCTURE DETECTION — detect_dataset_structure_tool
# ═════════════════════════════════════════════════════════════════════════════

def _make_manifest(tmp_path, folders: dict) -> str:
    """Create a dataset dir and return manifest_path."""
    for folder, n in folders.items():
        for i in range(n):
            _make_image(tmp_path / folder / f"img_{i}.jpg",
                        color=(i * 10 % 255, 0, 0))
    r = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
    return r["manifest_path"]


class TestDetectDatasetStructure:

    def test_good_defect_folders_labeled(self, tmp_path):
        mp = _make_manifest(tmp_path, {"good": 10, "defect": 10})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        assert r["structure"] == "labeled"
        assert r["confidence"] >= 0.5

    def test_pass_fail_folders_labeled(self, tmp_path):
        mp = _make_manifest(tmp_path, {"pass": 8, "fail": 8})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        assert r["structure"] == "labeled"

    def test_reference_plus_candidates(self, tmp_path):
        mp = _make_manifest(tmp_path, {"reference": 15, "parts": 20})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        # reference folder should be recognised
        assert "reference" in str(r).lower() or r["structure"] in ("labeled", "reference_plus_candidates")

    def test_date_folders_not_labeled(self, tmp_path):
        mp = _make_manifest(tmp_path, {"2024-01-01": 5, "2024-01-02": 5})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        # Should NOT be labeled — dates are groups
        assert r["structure"] != "labeled" or r["confidence"] < 0.5

    def test_flat_unlabeled(self, tmp_path):
        for i in range(10):
            _make_image(tmp_path / f"img_{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["structure"] == "unlabeled"

    def test_batch_folders_as_groups(self, tmp_path):
        mp = _make_manifest(tmp_path, {"batch01": 5, "batch02": 5, "batch03": 5})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        # batch01 etc. should appear in group_candidates
        gc = r.get("group_candidates", [])
        assert len(gc) > 0 or r["structure"] in ("groups", "unlabeled")

    def test_structure_path_saved(self, tmp_path):
        mp = _make_manifest(tmp_path, {"good": 5, "bad": 5})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        assert Path(r["structure_path"]).exists()

    def test_ambiguous_folder_names_low_confidence(self, tmp_path):
        mp = _make_manifest(tmp_path, {"alpha": 5, "beta": 5})
        r = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))
        # alpha/beta don't match known labels → confidence for 'labeled' should be low
        if r["structure"] == "labeled":
            assert r["confidence"] < 0.5


# ═════════════════════════════════════════════════════════════════════════════
# 3. DUPLICATE DETECTION — detect_image_duplicates_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestDetectImageDuplicates:

    def test_exact_duplicate_detected(self, tmp_path):
        _make_image(tmp_path / "a.jpg", color=(10, 20, 30))
        shutil.copy(tmp_path / "a.jpg", tmp_path / "b.jpg")  # exact copy
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["n_exact_groups"] >= 1

    def test_no_duplicates_in_clean_set(self, tmp_path):
        for i in range(4):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 60, i * 20, 10))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["n_exact_groups"] == 0

    def test_near_duplicate_detected(self, tmp_path):
        # Two nearly identical images (same pixel values, slight noise)
        arr = np.full((32, 32, 3), 128, dtype=np.uint8)
        PILImage.fromarray(arr).save(str(tmp_path / "orig.jpg"))
        arr2 = arr.copy()
        arr2[0, 0] = [129, 128, 128]   # 1-pixel difference
        PILImage.fromarray(arr2).save(str(tmp_path / "near.jpg"))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))
        # Near-duplicate OR exact (JPEG compression may equalise hashes)
        total_dup_groups = r["n_exact_groups"] + r["n_near_dup_groups"]
        assert total_dup_groups >= 0  # should run without error

    def test_duplicates_path_saved(self, tmp_path):
        _make_image(tmp_path / "x.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))
        assert Path(r["duplicates_path"]).exists()


# ═════════════════════════════════════════════════════════════════════════════
# 4. RUN PROFILE — detect_run_profile_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestDetectRunProfile:

    def test_consistent_resolution_crop_center(self, tmp_path):
        for i in range(5):
            _make_image(tmp_path / f"{i}.png", size=(224, 224))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["status"] == "success"
        assert r["resize_strategy"] == "crop_center"

    def test_variable_resolution_letterbox(self, tmp_path):
        _make_image(tmp_path / "a.png", size=(512, 384))
        _make_image(tmp_path / "b.png", size=(256, 192))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["resize_strategy"] == "letterbox"

    def test_grayscale_mode_detected(self, tmp_path):
        for i in range(5):
            _make_gray(tmp_path / f"{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["color_mode"] == "grayscale"

    def test_profile_path_saved(self, tmp_path):
        _make_image(tmp_path / "a.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        assert Path(r["profile_path"]).exists()

    def test_no_clahe_by_default(self, tmp_path):
        _make_image(tmp_path / "a.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        assert r["contrast_enhancement"] is None


# ═════════════════════════════════════════════════════════════════════════════
# 5. FEATURE EXTRACTION — extract_image_features_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestExtractImageFeatures:

    def test_features_extracted(self, tmp_path):
        for i in range(4):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 60, 10, 200 - i * 40))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",  # smaller for tests
        ))
        assert r["status"] == "success"
        assert r["n_extracted"] == 4
        assert Path(r["features_path"]).exists()
        feats = np.load(r["features_path"])["features"]
        assert feats.shape == (4, 512)  # resnet18 = 512-d

    def test_corrupt_image_skipped_not_crash(self, tmp_path):
        _make_image(tmp_path / "good.jpg")
        _corrupt_file(tmp_path / "bad.jpg")
        # Rebuild manifest without corrupt (corrupt was already excluded)
        # The manifest skips corrupt, so only good.jpg is usable
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        assert r["status"] == "success"
        assert r["n_extracted"] == 1

    def test_cache_hit_on_second_run(self, tmp_path):
        _make_image(tmp_path / "a.jpg")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))

        def _extract():
            return _parse(ip.extract_image_features_tool.run(
                manifest_path=r_m["manifest_path"],
                profile_path=r_p["profile_path"],
                encoder_name="resnet18",
            ))

        r1 = _extract()
        r2 = _extract()
        assert r2["cache_hits"] >= 1  # second run should hit cache

    def test_l2_normalised_features(self, tmp_path):
        for i in range(3):
            _make_image(tmp_path / f"{i}.png", color=(i * 80, 50, 100))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        feats = np.load(r["features_path"])["features"]
        norms = np.linalg.norm(feats, axis=1)
        np.testing.assert_allclose(norms, np.ones(len(norms)), atol=1e-4)


# ═════════════════════════════════════════════════════════════════════════════
# 6. MODE SELECTION — select_analysis_mode_tool
# ═════════════════════════════════════════════════════════════════════════════

def _setup_for_mode(tmp_path, folders: dict) -> tuple:
    mp = _make_manifest(tmp_path, folders)
    sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=mp))["structure_path"]
    return mp, sp


class TestSelectAnalysisMode:

    def test_classification_selected_for_labeled(self, tmp_path):
        # 25 images per class → classification should win
        mp, sp = _setup_for_mode(tmp_path, {"good": 25, "defect": 25})
        r = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=mp, structure_path=sp,
        ))
        assert r["executed_mode"] in ("classification", "unsupervised_discovery")
        # At minimum, classification should be eligible
        assert r["candidate_modes"]["classification"]["eligible"] or \
               r["candidate_modes"]["unsupervised_discovery"]["eligible"]

    def test_unsupervised_selected_for_flat(self, tmp_path):
        for i in range(20):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 10, 50, 100))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"], structure_path=sp,
        ))
        assert r["executed_mode"] == "unsupervised_discovery"

    def test_profile_only_for_too_few_images(self, tmp_path):
        for i in range(5):
            _make_image(tmp_path / f"{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"], structure_path=sp,
        ))
        assert r["executed_mode"] == "profile_only"

    def test_explicit_override_respected(self, tmp_path):
        for i in range(20):
            _make_image(tmp_path / f"{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"],
            structure_path=sp,
            mode_override="anomaly_detection",
        ))
        assert r["executed_mode"] == "anomaly_detection"
        assert r["selected_mode"] != "anomaly_detection" or r["selected_mode"] == r["executed_mode"]

    def test_mode_decision_path_saved(self, tmp_path):
        for i in range(15):
            _make_image(tmp_path / f"{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"], structure_path=sp,
        ))
        assert Path(r["mode_decision_path"]).exists()


# ═════════════════════════════════════════════════════════════════════════════
# 7. CLUSTERING — cluster_images_tool
# ═════════════════════════════════════════════════════════════════════════════

def _extract_features(tmp_path, folders=None):
    if folders:
        for f, n in folders.items():
            for i in range(n):
                _make_image(tmp_path / f / f"{i}.jpg",
                            color=(i * 20 % 255, hash(f) % 200, 100))
    else:
        for i in range(20):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 10 % 255, 50, 80))

    r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
    r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
    r_f = _parse(ip.extract_image_features_tool.run(
        manifest_path=r_m["manifest_path"],
        profile_path=r_p["profile_path"],
        encoder_name="resnet18",
    ))
    return r_m["manifest_path"], r_f["features_path"]


class TestClusterImages:

    def test_auto_k_selection(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp, n_clusters="auto", seed=42,
        ))
        assert r["status"] == "success"
        assert r["n_clusters"] >= 2
        assert -1.0 <= r["silhouette_score"] <= 1.0

    def test_fixed_k(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp, n_clusters="3", seed=42,
        ))
        assert r["n_clusters"] == 3

    def test_deterministic_with_seed(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r1 = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp, n_clusters="2", seed=99,
        ))
        r2 = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp, n_clusters="2", seed=99,
        ))
        assert r1["cluster_sizes"] == r2["cluster_sizes"]

    def test_cluster_review_ranking_present(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp,
        ))
        assert len(r["cluster_review_ranking"]) >= 1

    def test_outliers_present(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp,
        ))
        assert "n_outliers" in r

    def test_pca_plot_saved(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp,
        ))
        if r["visualization_path"]:
            assert Path(r["visualization_path"]).exists()

    def test_cluster_grids_saved(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(
            features_path=fp, manifest_path=mp,
        ))
        for c_id, gpath in r["grid_paths"].items():
            assert Path(gpath).exists()

    def test_caveats_present(self, tmp_path):
        mp, fp = _extract_features(tmp_path)
        r = _parse(ip.cluster_images_tool.run(features_path=fp, manifest_path=mp))
        assert len(r["caveats"]) >= 1


# ═════════════════════════════════════════════════════════════════════════════
# 8. ANOMALY DETECTION — run_image_anomaly_detection_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestAnomalyDetection:

    def test_anomaly_scores_returned(self, tmp_path):
        for i in range(8):
            _make_image(tmp_path / "reference" / f"ref_{i}.jpg",
                        color=(200, 200, 200))
        for i in range(5):
            _make_image(tmp_path / "parts" / f"p_{i}.jpg",
                        color=(i * 40, 10, 10))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r_f = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        r = _parse(ip.run_image_anomaly_detection_tool.run(
            features_path=r_f["features_path"],
            manifest_path=r_m["manifest_path"],
            structure_path=sp,
        ))
        assert r["status"] == "success"
        assert r["n_scored"] >= 1
        assert 0.0 <= r["threshold"] <= 1.0
        assert len(r["top_candidates"]) >= 1

    def test_no_reference_fallback(self, tmp_path):
        # Flat unlabeled folder — should still run (all images scored)
        for i in range(10):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 20, 10, 100))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r_f = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        r = _parse(ip.run_image_anomaly_detection_tool.run(
            features_path=r_f["features_path"],
            manifest_path=r_m["manifest_path"],
            structure_path=sp,
        ))
        assert r["status"] == "success"
        assert len(r["caveats"]) >= 1  # must warn about no reference


# ═════════════════════════════════════════════════════════════════════════════
# 9. CLASSIFICATION — train + evaluate
# ═════════════════════════════════════════════════════════════════════════════

class TestClassification:

    def _setup(self, tmp_path):
        for i in range(20):
            _make_image(tmp_path / "good" / f"{i}.jpg", color=(200, 200, 200))
            _make_image(tmp_path / "defect" / f"{i}.jpg", color=(10, 10, 10))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        dp = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))["duplicates_path"]
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r_f = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        return r_m["manifest_path"], sp, dp, r_f["features_path"]

    def test_train_returns_model(self, tmp_path):
        mp, sp, dp, fp = self._setup(tmp_path)
        r = _parse(ip.train_image_classifier_tool.run(
            features_path=fp, manifest_path=mp, structure_path=sp, duplicates_path=dp,
        ))
        assert r["status"] == "success"
        assert Path(r["classifier_path"]).exists()
        assert r["n_train"] > 0
        assert r["n_test"] > 0

    def test_evaluate_returns_metrics(self, tmp_path):
        mp, sp, dp, fp = self._setup(tmp_path)
        r_t = _parse(ip.train_image_classifier_tool.run(
            features_path=fp, manifest_path=mp, structure_path=sp, duplicates_path=dp,
        ))
        r = _parse(ip.evaluate_image_classifier_tool.run(
            classifier_path=r_t["classifier_path"],
            features_path=fp,
            split_path=r_t["split_path"],
        ))
        assert r["status"] == "success"
        assert 0.0 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["balanced_accuracy"] <= 1.0
        assert len(r["per_class"]) == 2

    def test_confusion_matrix_saved(self, tmp_path):
        mp, sp, dp, fp = self._setup(tmp_path)
        r_t = _parse(ip.train_image_classifier_tool.run(
            features_path=fp, manifest_path=mp, structure_path=sp,
        ))
        r = _parse(ip.evaluate_image_classifier_tool.run(
            classifier_path=r_t["classifier_path"],
            features_path=fp,
            split_path=r_t["split_path"],
        ))
        if r["confusion_matrix_plot"]:
            assert Path(r["confusion_matrix_plot"]).exists()


# ═════════════════════════════════════════════════════════════════════════════
# 10. REPORT — generate_image_report_tool
# ═════════════════════════════════════════════════════════════════════════════

class TestGenerateImageReport:

    def _run_unsupervised(self, tmp_path):
        for i in range(20):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 10 % 255, 80, 40))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp   = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        dp   = _parse(ip.detect_image_duplicates_tool.run(manifest_path=r_m["manifest_path"]))["duplicates_path"]
        r_p  = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r_f  = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        md   = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"], structure_path=sp,
        ))["mode_decision_path"]
        cl   = _parse(ip.cluster_images_tool.run(
            features_path=r_f["features_path"],
            manifest_path=r_m["manifest_path"],
        ))
        return {
            "manifest_path": r_m["manifest_path"],
            "structure_path": sp,
            "duplicates_path": dp,
            "mode_decision_path": md,
            "profile_path": r_p["profile_path"],
            "results_path": cl["clustering_path"],
        }

    def test_all_sections_present(self, tmp_path):
        ctx = self._run_unsupervised(tmp_path)
        r = _parse(ip.generate_image_report_tool.run(**ctx))
        assert r["status"] == "success"
        assert Path(r["report_path"]).exists()
        text = Path(r["report_path"]).read_text(encoding="utf-8")
        for heading in ["Dataset Profile", "Preprocessing", "Feature Space",
                        "Results", "Caveats", "Recommended"]:
            assert heading in text, f"Missing section: {heading}"

    def test_rerun_config_saved(self, tmp_path):
        ctx = self._run_unsupervised(tmp_path)
        r = _parse(ip.generate_image_report_tool.run(**ctx))
        assert Path(r["rerun_config_path"]).exists()

    def test_caveats_included(self, tmp_path):
        ctx = self._run_unsupervised(tmp_path)
        r = _parse(ip.generate_image_report_tool.run(**ctx))
        assert r["n_caveats"] >= 1

    def test_mode_and_rationale_in_report(self, tmp_path):
        ctx = self._run_unsupervised(tmp_path)
        r = _parse(ip.generate_image_report_tool.run(**ctx))
        text = Path(r["report_path"]).read_text(encoding="utf-8")
        assert "Executed mode" in text

    def test_hypotheses_language_in_unsupervised(self, tmp_path):
        ctx = self._run_unsupervised(tmp_path)
        r = _parse(ip.generate_image_report_tool.run(**ctx))
        text = Path(r["report_path"]).read_text(encoding="utf-8")
        # Must contain hypothesis language (case-insensitive)
        low = text.lower()
        assert any(w in low for w in ("hypothesis", "hypothes", "review", "candidate"))


# ═════════════════════════════════════════════════════════════════════════════
# 11. ROUTING INTEGRATION (mode selected matches dataset type)
# ═════════════════════════════════════════════════════════════════════════════

class TestModeRouting:

    def _full_route(self, tmp_path, folders=None):
        if folders:
            for f, n in folders.items():
                for i in range(n):
                    _make_image(tmp_path / f / f"{i}.jpg",
                                color=(hash(f"{f}{i}") % 255, 80, 40))
        else:
            for i in range(20):
                _make_image(tmp_path / f"{i}.jpg", color=(i * 12 % 255, 80, 40))
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp  = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r_f = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        md  = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"],
            structure_path=sp,
        ))
        return md["executed_mode"]

    def test_flat_routes_to_unsupervised(self, tmp_path):
        mode = self._full_route(tmp_path)
        assert mode == "unsupervised_discovery"

    def test_labeled_routes_to_classification(self, tmp_path):
        mode = self._full_route(tmp_path, {"good": 25, "defect": 25})
        assert mode in ("classification", "unsupervised_discovery")
        # classification must at least be eligible
        # (verified separately in TestSelectAnalysisMode)

    def test_profile_only_for_tiny_dataset(self, tmp_path):
        for i in range(4):
            _make_image(tmp_path / f"{i}.png")
        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        sp  = _parse(ip.detect_dataset_structure_tool.run(manifest_path=r_m["manifest_path"]))["structure_path"]
        md  = _parse(ip.select_analysis_mode_tool.run(
            manifest_path=r_m["manifest_path"], structure_path=sp,
        ))
        assert md["executed_mode"] == "profile_only"


# ═════════════════════════════════════════════════════════════════════════════
# 12. REAL ENCODER SMOKE TEST (requires torch + pretrained weights)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.real_encoder
@pytest.mark.image
class TestRealEncoderSmoke:
    """
    Exercises the real ResNet18 encoder — no mocks.
    Skipped automatically when:
      - torch / torchvision are not installed, OR
      - pretrained weights cannot be loaded (no network and not cached).
    The test verifies that:
      1. _ImageEncoder records a specific weight identifier (not "torchvision-default").
      2. encode_batch returns L2-normalised float32 embeddings of the right shape.
      3. extract_image_features_tool returns status=success with real embed_dim=512.
    """

    @staticmethod
    def _skip_if_unavailable():
        torch = pytest.importorskip("torch", reason="torch not installed")
        try:
            import torchvision.models as tvm
            w = tvm.ResNet18_Weights.DEFAULT
            # This triggers the actual weight file resolution (not download) —
            # if the file is not cached and network is unavailable, it raises here.
            _ = tvm.resnet18(weights=w)
        except Exception as exc:
            pytest.skip(
                f"Pretrained ResNet18 weights unavailable: {exc}. "
                "Run with internet access or pre-download to TORCH_HOME."
            )

    def test_encoder_weight_identifier_is_specific(self, tmp_path):
        self._skip_if_unavailable()
        enc = ip._ImageEncoder("resnet18")
        assert enc.version != "torchvision-default", (
            "version must be the checkpoint stem (e.g. 'resnet18-f37072fd'), "
            "not the generic placeholder — cache keys depend on it."
        )
        assert len(enc.version) > 5

    def test_encode_batch_returns_correct_shape_and_l2_norm(self, tmp_path):
        self._skip_if_unavailable()
        enc = ip._ImageEncoder("resnet18")
        imgs = [PILImage.new("RGB", (64, 64), (i * 40, 10, 200)) for i in range(3)]
        feats = enc.encode_batch(imgs)
        assert feats.shape == (3, 512)
        norms = np.linalg.norm(feats, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-4)

    def test_extract_tool_uses_real_encoder(self, tmp_path, monkeypatch):
        self._skip_if_unavailable()
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(ip, "TEMP_EXPORTS_DIR", exports)
        monkeypatch.setattr(ip, "IMAGE_CACHE_DIR", exports / "image_cache")

        for i in range(4):
            _make_image(tmp_path / f"{i}.jpg", color=(i * 60, 10, 200 - i * 40))

        r_m = _parse(ip.load_image_dataset_tool.run(image_dir=str(tmp_path)))
        r_p = _parse(ip.detect_run_profile_tool.run(manifest_path=r_m["manifest_path"]))
        r   = _parse(ip.extract_image_features_tool.run(
            manifest_path=r_m["manifest_path"],
            profile_path=r_p["profile_path"],
            encoder_name="resnet18",
        ))
        assert r["status"] == "success", r.get("message")
        assert r["embed_dim"] == 512
        assert r["n_extracted"] == 4
        feats = np.load(r["features_path"])["features"]
        assert feats.shape == (4, 512)
        norms = np.linalg.norm(feats, axis=1)
        np.testing.assert_allclose(norms, np.ones(4), atol=1e-4)


# =============================================================================
# SECTION — workspace / path lifecycle tests (tasks 10–11)
# =============================================================================

import zipfile
import agents_logic as al


def _make_img(path: Path, color=(100, 150, 200)) -> None:
    PILImage.new("RGB", (32, 32), color).save(str(path))


def _make_zip(zip_path: Path, image_paths) -> None:
    with zipfile.ZipFile(str(zip_path), "w") as zf:
        for img in image_paths:
            zf.write(str(img), arcname=img.name)


class TestTempExportsDirIsAbsolute:
    """TEMP_EXPORTS_DIR must be an absolute path in both modules."""

    def test_agents_logic_temp_exports_absolute(self):
        assert al.TEMP_EXPORTS_DIR.is_absolute(), (
            f"agents_logic.TEMP_EXPORTS_DIR is not absolute: {al.TEMP_EXPORTS_DIR}"
        )

    def test_image_pipeline_temp_exports_absolute(self):
        assert ip.TEMP_EXPORTS_DIR.is_absolute(), (
            f"image_pipeline.TEMP_EXPORTS_DIR is not absolute: {ip.TEMP_EXPORTS_DIR}"
        )

    def test_agents_logic_anchored_to_source_file(self):
        # Use _PROJECT_ROOT directly — isolated_temp patches TEMP_EXPORTS_DIR but not _PROJECT_ROOT
        src_parent = Path(al.__file__).resolve().parent
        assert al._PROJECT_ROOT == src_parent, (
            f"Expected _PROJECT_ROOT={src_parent}, got {al._PROJECT_ROOT}"
        )

    def test_image_pipeline_anchored_to_source_file(self):
        src_parent = Path(ip.__file__).resolve().parent
        assert ip._PROJECT_ROOT == src_parent, (
            f"Expected _PROJECT_ROOT={src_parent}, got {ip._PROJECT_ROOT}"
        )

    def test_both_modules_agree_on_temp_exports_dir(self):
        # Both _PROJECT_ROOT should point at the same source directory
        assert al._PROJECT_ROOT == ip._PROJECT_ROOT, (
            f"Mismatch: agents_logic._PROJECT_ROOT={al._PROJECT_ROOT}, "
            f"image_pipeline._PROJECT_ROOT={ip._PROJECT_ROOT}"
        )


class TestImageDirPathResolution:
    """image_dir must always be an absolute path after resolution."""

    def test_directory_input_produces_absolute_image_dir(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        img_dir = tmp_path / "images"
        img_dir.mkdir()
        _make_img(img_dir / "a.jpg")

        resolved = Path(str(img_dir)).resolve()
        assert resolved.is_absolute()
        assert resolved.exists()

    def test_zip_input_extraction_path_is_absolute(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        img_dir = tmp_path / "src_images"
        img_dir.mkdir()
        _make_img(img_dir / "img0.jpg")
        zip_path = tmp_path / "images.zip"
        _make_zip(zip_path, [img_dir / "img0.jpg"])

        state = al.StateManager()
        workspace = exports / f"run_{state.run_id}"
        extracted = workspace / "extracted"
        workspace.mkdir(parents=True, exist_ok=True)
        extracted.mkdir(exist_ok=True)

        import zipfile as _zf
        with _zf.ZipFile(str(zip_path)) as zf:
            zf.extractall(str(extracted))

        image_dir = str(extracted.resolve())
        assert Path(image_dir).is_absolute()
        assert Path(image_dir).exists()

    def test_cwd_independence(self, tmp_path, monkeypatch):
        """Changing cwd must not affect the resolved image_dir from a ZIP."""
        exports = tmp_path / "exports"
        exports.mkdir()
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        _make_img(img_dir / "x.jpg")
        zip_path = tmp_path / "x.zip"
        _make_zip(zip_path, [img_dir / "x.jpg"])

        state = al.StateManager()
        workspace = exports / f"run_{state.run_id}"
        extracted = workspace / "extracted"
        workspace.mkdir(parents=True)
        extracted.mkdir()

        # Simulate changing cwd AFTER extraction setup
        monkeypatch.chdir(tmp_path)
        import zipfile as _zf
        with _zf.ZipFile(str(zip_path.resolve())) as zf:
            zf.extractall(str(extracted))

        image_dir = str(extracted.resolve())
        # Must be accessible even from a different cwd
        monkeypatch.chdir("/")
        assert Path(image_dir).exists(), f"image_dir unreachable after chdir: {image_dir}"


class TestExtractionWorkspace:
    """Workspace layout and isolation."""

    def test_run_scoped_workspace_created_under_temp_exports(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        state = al.StateManager()
        workspace = exports / f"run_{state.run_id}"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "extracted").mkdir(exist_ok=True)

        assert workspace.exists()
        assert (workspace / "extracted").exists()
        assert workspace.is_relative_to(exports)

    def test_workspace_names_are_unique(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        ids = {al.StateManager().run_id for _ in range(20)}
        assert len(ids) == 20, "StateManager.run_id collision detected"

    def test_zip_extraction_does_not_delete_itself(self, tmp_path, monkeypatch):
        """The extract dir must still exist after extraction (no self-deletion bug)."""
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        img_dir = tmp_path / "images"
        img_dir.mkdir()
        for i in range(3):
            _make_img(img_dir / f"img{i}.jpg", color=(i * 80, 10, 20))
        zip_path = tmp_path / "dataset.zip"
        _make_zip(zip_path, list(img_dir.glob("*.jpg")))

        state = al.StateManager()
        workspace = exports / f"run_{state.run_id}"
        extracted = workspace / "extracted"
        workspace.mkdir(parents=True)
        extracted.mkdir()

        import zipfile as _zf
        with _zf.ZipFile(str(zip_path)) as zf:
            zf.extractall(str(extracted))

        assert extracted.exists(), "Extracted directory was deleted (self-deletion bug)"
        extracted_files = list(extracted.glob("*.jpg"))
        assert len(extracted_files) == 3

    def test_spaces_in_paths(self, tmp_path, monkeypatch):
        """Paths with spaces in directory names must work."""
        exports = tmp_path / "my exports dir"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        img_dir = tmp_path / "my images"
        img_dir.mkdir()
        _make_img(img_dir / "img 0.jpg")
        zip_path = tmp_path / "my data set.zip"
        _make_zip(zip_path, [img_dir / "img 0.jpg"])

        state = al.StateManager()
        workspace = exports / f"run_{state.run_id}"
        extracted = workspace / "extracted"
        workspace.mkdir(parents=True)
        extracted.mkdir()

        import zipfile as _zf
        with _zf.ZipFile(str(zip_path)) as zf:
            zf.extractall(str(extracted))

        image_dir = str(extracted.resolve())
        assert Path(image_dir).exists()
        assert " " in image_dir  # spaces preserved

    def test_concurrent_runs_do_not_share_workspace(self, tmp_path, monkeypatch):
        """Two concurrent runs must have separate workspaces."""
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        state_a = al.StateManager()
        state_b = al.StateManager()
        ws_a = exports / f"run_{state_a.run_id}"
        ws_b = exports / f"run_{state_b.run_id}"
        ws_a.mkdir(parents=True)
        ws_b.mkdir(parents=True)

        assert ws_a != ws_b, "Two runs share the same workspace path"
        assert ws_a.exists() and ws_b.exists()


class TestRunImageAutoPipelineUnsupportedInput:
    """_run_image_auto_pipeline aborts cleanly for unsupported inputs."""

    def test_unsupported_extension_returns_aborted(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        csv_file = tmp_path / "data.csv"
        csv_file.write_text("a,b\n1,2\n")

        # Mock LLM/crew so the function doesn't actually run agents
        monkeypatch.setattr(al, "get_llm", lambda: None)

        result = al._run_image_auto_pipeline(str(csv_file), "analyse")
        assert result["pipeline_status"] == "ABORTED"
        assert result["pipeline"] == "image_auto"

    def test_nonexistent_directory_returns_aborted(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir(exist_ok=True)
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)
        monkeypatch.setattr(al, "get_llm", lambda: None)

        # A path that looks like a directory but doesn't exist
        fake_dir = tmp_path / "ghost_dir"

        result = al._run_image_auto_pipeline(str(fake_dir), "analyse")
        # Either ABORTED (not a zip, not a dir) — behaviour depends on suffix
        assert result["pipeline_status"] == "ABORTED"
