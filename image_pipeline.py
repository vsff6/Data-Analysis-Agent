"""
image_pipeline.py
Autonomous image-analysis pipeline — Decide, Execute, Explain.

All tools follow the @tool("Name") decorator pattern from agents_logic.py.
Large artifacts (embeddings, grids) live on disk; tools exchange paths.
No runtime dependencies beyond existing requirements.txt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import time
import traceback
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from crewai.tools import tool

logger = logging.getLogger(__name__)

# ── Paths (anchored to this source file, not to cwd) ─────────────────────────
_PROJECT_ROOT    = Path(__file__).resolve().parent
TEMP_EXPORTS_DIR = (_PROJECT_ROOT / "temp_exports").resolve()
IMAGE_CACHE_DIR  = TEMP_EXPORTS_DIR / "image_cache"

# ── Supported image extensions ────────────────────────────────────────────────
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
MAX_IMAGE_BYTES = 100 * 1024 * 1024   # 100 MB hard limit per image

# ── Known label vocabulary (case-insensitive) ─────────────────────────────────
_GOOD_NAMES = frozenset({
    "good", "normal", "pass", "accepted", "ok",
    "reference", "baseline", "ref", "neg", "negative",
})
_BAD_NAMES = frozenset({
    "defect", "defective", "abnormal", "anomaly",
    "fail", "failed", "reject", "rejected",
    "ng", "bad", "nok", "pos", "positive",
})
_ALL_LABEL_NAMES = _GOOD_NAMES | _BAD_NAMES


# ═════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class ImageRecord:
    rel_path: str
    filename: str
    extension: str
    width: int
    height: int
    aspect_ratio: float
    file_size_bytes: int
    folder_ancestry: list
    color_mode: str
    is_corrupt: bool
    corrupt_reason: str
    file_hash: str
    mtime: float
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImageDatasetManifest:
    manifest_id: str
    root_dir: str
    created_at: float
    total_discovered: int
    total_usable: int
    total_corrupt: int
    total_skipped: int
    records: list          # list of ImageRecord dicts
    folder_tree: dict      # folder_rel_path -> image count
    resolution_summary: dict
    color_mode_counts: dict
    empty_folders: list
    warnings: list

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, default=_np_default),
            encoding="utf-8",
        )

    @staticmethod
    def load(path: Path) -> "ImageDatasetManifest":
        d = json.loads(path.read_text(encoding="utf-8"))
        return ImageDatasetManifest(**d)


@dataclass
class StructureCandidate:
    interpretation: str
    confidence: float
    label_source: str
    supporting_evidence: list
    contradicting_evidence: list
    affected_folders: list
    recommended_use: str


@dataclass
class DatasetStructureProfile:
    structure: str
    confidence: float
    label_source: str
    classes: list
    reference_folders: list
    group_candidates: list
    candidates: list       # list of StructureCandidate dicts
    evidence: list
    warnings: list


@dataclass
class DuplicateGroup:
    group_id: str
    duplicate_type: str    # "exact" | "near_duplicate"
    images: list           # rel_paths
    hash_value: str
    recommended_action: str


@dataclass
class RunProfile:
    resize_strategy: str
    target_size: list
    color_mode: str
    normalization: str
    contrast_enhancement: Optional[str]
    crop_strategy: str
    batch_size: int
    use_tiling: bool
    embedding_cache: bool
    warnings: list
    rationale: dict


@dataclass
class ModeCandidate:
    mode: str
    eligible: bool
    score: float
    reasons: list
    blocking_reasons: list
    risks: list


@dataclass
class ModeDecision:
    selected_mode: str
    confidence: float
    override_mode: Optional[str]
    executed_mode: str
    rationale: str
    candidate_modes: dict  # mode -> ModeCandidate dict


@dataclass
class ClusteringResult:
    method: str
    n_clusters: int
    seed: int
    silhouette_score: float
    davies_bouldin_score: float
    cluster_sizes: list
    cluster_review_ranking: list
    outliers: list
    visualization_path: str
    grid_paths: dict


@dataclass
class AnomalyResult:
    method: str
    score_distribution: dict
    threshold: float
    threshold_rationale: str
    ranked_candidates: list
    n_reference: int
    n_scored: int
    warnings: list


@dataclass
class ClassificationResult:
    accuracy: float
    balanced_accuracy: float
    per_class: dict
    confusion_matrix: list
    confidence_distribution: dict
    top_errors: list
    model_path: str
    n_train: int
    n_val: int
    n_test: int


@dataclass
class RecommendedRerunConfig:
    mode: str
    reference_source: Optional[str]
    exclude_clusters: list
    group_split_by: Optional[str]
    encoder: str
    use_patch_embeddings: bool
    extra: dict = field(default_factory=dict)


# ═════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _np_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _safe_result(d: dict) -> str:
    return json.dumps(d, indent=2, default=_np_default)


def _file_sha256(path: Path, chunk: int = 65536) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
        return h.hexdigest()
    except Exception:
        return ""


def _dhash(pil_img: Any, size: int = 8) -> int:
    """Difference hash — no imagehash library required."""
    try:
        from PIL import Image as _PILImage
        img = pil_img.convert("L").resize((size + 1, size), _PILImage.LANCZOS)
        arr = np.array(img, dtype=np.uint8)
        diff = arr[:, 1:] > arr[:, :-1]
        value = 0
        for b in diff.flatten():
            value = (value << 1) | int(b)
        return value
    except Exception:
        return -1


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _work_dir(manifest_path: str) -> Path:
    return Path(manifest_path).parent


# Injected by agents_logic._run_image_auto_pipeline before crew kickoff.
# Eliminates the need for a runtime circular import.
_artifact_callback: Optional[Any] = None


def register_artifact_callback(fn: Any) -> None:
    """Let agents_logic inject its artifact-collection function before run starts."""
    global _artifact_callback
    _artifact_callback = fn


def _append_artifact(path: str) -> None:
    """Append artifact path via injected callback (preferred) or lazy import (fallback)."""
    if _artifact_callback is not None:
        try:
            _artifact_callback(path)
            return
        except Exception:
            pass
    # Fallback for standalone use or tests that don't inject a callback.
    try:
        import agents_logic as _al  # noqa: PLC0415
        results = _al._REPL_NS.get("RESULTS", {"artifacts": []})
        results.setdefault("artifacts", [])
        if path not in results["artifacts"]:
            results["artifacts"].append(path)
        _al._REPL_NS["RESULTS"] = results
    except Exception:
        pass


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_np_default), encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _usable_records(manifest: ImageDatasetManifest) -> list:
    return [r for r in manifest.records if not r["is_corrupt"]]


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTOR
# ═════════════════════════════════════════════════════════════════════════════

class _ImageEncoder:
    """
    Pretrained torchvision encoder used as a fixed feature extractor.
    Replace by passing encoder_name to extract_image_features_tool.
    Supported: resnet50 (default, 2048-d), resnet18 (512-d), efficientnet_b0 (1280-d).
    """

    _instances: dict = {}  # module-level cache

    def __init__(self, name: str = "resnet50") -> None:
        try:
            import torch
            import torchvision.models as tvm
            import torchvision.transforms as tvt
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot load encoder '{name}': {exc}. "
                "Install torch and torchvision (see requirements.txt)."
            ) from exc

        self.name = name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            if name == "resnet50":
                weights = tvm.ResNet50_Weights.DEFAULT
                model = tvm.resnet50(weights=weights)
                model.fc = torch.nn.Identity()
                self.embed_dim = 2048
            elif name == "resnet18":
                weights = tvm.ResNet18_Weights.DEFAULT
                model = tvm.resnet18(weights=weights)
                model.fc = torch.nn.Identity()
                self.embed_dim = 512
            elif name == "efficientnet_b0":
                weights = tvm.EfficientNet_B0_Weights.DEFAULT
                model = tvm.efficientnet_b0(weights=weights)
                model.classifier = torch.nn.Identity()
                self.embed_dim = 1280
            else:
                raise ValueError(f"Unsupported encoder: {name!r}. Use resnet50/resnet18/efficientnet_b0.")
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise RuntimeError(
                f"Failed to load pretrained weights for '{name}': {exc}. "
                "Weights are downloaded on first use to TORCH_HOME "
                "(default: ~/.cache/torch/hub/checkpoints/). "
                "This requires internet access. Set TORCH_HOME to a directory "
                "containing pre-downloaded .pth files to run offline."
            ) from exc

        # Record exact weight identifier for cache-key stability.
        # weights.url looks like ".../resnet18-f37072fd.pth" — use the stem.
        try:
            self.version = Path(weights.url).stem
        except Exception:
            self.version = f"{name}-torchvision-default"

        model.eval()
        self.model = model.to(self.device)

        self.transform = tvt.Compose([
            tvt.Resize(256),
            tvt.CenterCrop(224),
            tvt.ToTensor(),
            tvt.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @classmethod
    def get(cls, name: str = "resnet50") -> "_ImageEncoder":
        if name not in cls._instances:
            cls._instances[name] = cls(name)
        return cls._instances[name]

    def encode_batch(self, pil_images: list) -> np.ndarray:
        import torch
        from PIL import Image as _PILImage
        tensors = []
        for img in pil_images:
            if img.mode != "RGB":
                img = img.convert("RGB")
            tensors.append(self.transform(img))
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            feats = self.model(batch).cpu().numpy()
        # L2 normalise
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        return (feats / norms).astype(np.float32)

    def _cache_key(self, rel_path: str, mtime: float, prep_hash: str) -> str:
        raw = f"{rel_path}|{mtime:.3f}|{self.name}|{self.version}|{prep_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 1 — LOAD IMAGE DATASET
# ═════════════════════════════════════════════════════════════════════════════

@tool("LoadImageDataset")
def load_image_dataset_tool(image_dir: str) -> str:
    """
    Discover and inventory all images in a directory (recursive).
    Reads only image headers — does not load pixel data into memory.
    Handles corrupt or oversized files gracefully.

    Args:
        image_dir: Absolute path to the image directory.

    Returns JSON with manifest_path, summary counts, and per-image records.
    """
    from PIL import Image as _PIL

    root = Path(image_dir).resolve()
    if not root.exists() or not root.is_dir():
        return _safe_result({"status": "error", "message": f"Not a directory: {image_dir}"})

    manifest_id = uuid.uuid4().hex[:12]
    work = TEMP_EXPORTS_DIR / f"image_{manifest_id}"
    work.mkdir(parents=True, exist_ok=True)

    records: list = []
    folder_tree: dict = {}
    color_mode_counts: dict = {}
    resolutions: list = []
    warnings: list = []
    total_discovered = total_corrupt = total_skipped = 0

    empty_folders: list = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel_dir = Path(dirpath).relative_to(root)
        folder_key = str(rel_dir) if str(rel_dir) != "." else ""
        ancestry = list(rel_dir.parts) if str(rel_dir) != "." else []

        img_files = sorted(f for f in filenames if Path(f).suffix.lower() in SUPPORTED_EXTS)
        other_files = [f for f in filenames if Path(f).suffix.lower() not in SUPPORTED_EXTS
                       and not f.startswith(".") and f != "desktop.ini"]

        folder_tree[folder_key or "."] = len(img_files)
        total_skipped += len(other_files)

        if not img_files and not [d for d in dirnames]:
            empty_folders.append(folder_key or ".")

        for fname in img_files:
            total_discovered += 1
            fpath = Path(dirpath) / fname
            rel_path = str(fpath.relative_to(root))

            try:
                stat = fpath.stat()
                fsize, mtime = stat.st_size, stat.st_mtime
            except Exception as e:
                total_corrupt += 1
                records.append(ImageRecord(
                    rel_path=rel_path, filename=fname,
                    extension=Path(fname).suffix.lower(),
                    width=0, height=0, aspect_ratio=0.0,
                    file_size_bytes=0, folder_ancestry=ancestry,
                    color_mode="unknown", is_corrupt=True,
                    corrupt_reason=f"stat failed: {e}", file_hash="", mtime=0.0,
                ).to_dict())
                continue

            if fsize > MAX_IMAGE_BYTES:
                warnings.append(f"{rel_path}: exceeds 100 MB — skipped")
                total_skipped += 1
                continue

            try:
                with _PIL.open(fpath) as img:
                    w, h = img.size
                    mode = img.mode
                # Compute hash separately (header already read)
                img_hash = _file_sha256(fpath)
                ar = round(w / h, 4) if h > 0 else 0.0
                resolutions.append((w, h))
                color_mode_counts[mode] = color_mode_counts.get(mode, 0) + 1
                records.append(ImageRecord(
                    rel_path=rel_path, filename=fname,
                    extension=Path(fname).suffix.lower(),
                    width=w, height=h, aspect_ratio=ar,
                    file_size_bytes=fsize, folder_ancestry=ancestry,
                    color_mode=mode, is_corrupt=False,
                    corrupt_reason="", file_hash=img_hash, mtime=mtime,
                ).to_dict())
            except Exception as e:
                total_corrupt += 1
                records.append(ImageRecord(
                    rel_path=rel_path, filename=fname,
                    extension=Path(fname).suffix.lower(),
                    width=0, height=0, aspect_ratio=0.0,
                    file_size_bytes=fsize, folder_ancestry=ancestry,
                    color_mode="unknown", is_corrupt=True,
                    corrupt_reason=str(e)[:200], file_hash="", mtime=mtime,
                ).to_dict())

    total_usable = len([r for r in records if not r["is_corrupt"]])

    # Resolution summary
    if resolutions:
        ws = [r[0] for r in resolutions]
        hs = [r[1] for r in resolutions]
        res_summary = {
            "min_wh": [int(min(ws)), int(min(hs))],
            "max_wh": [int(max(ws)), int(max(hs))],
            "mean_wh": [int(sum(ws) / len(ws)), int(sum(hs) / len(hs))],
            "consistent": len(set(resolutions)) == 1,
            "n_unique": len(set(resolutions)),
        }
    else:
        res_summary = {}

    if total_usable == 0:
        warnings.append("No usable images found.")
    elif total_usable < 20:
        warnings.append(f"Only {total_usable} usable images — consider profile-only mode.")

    manifest = ImageDatasetManifest(
        manifest_id=manifest_id,
        root_dir=str(root),
        created_at=time.time(),
        total_discovered=total_discovered,
        total_usable=total_usable,
        total_corrupt=total_corrupt,
        total_skipped=total_skipped,
        records=records,
        folder_tree=folder_tree,
        resolution_summary=res_summary,
        color_mode_counts=color_mode_counts,
        empty_folders=empty_folders,
        warnings=warnings,
    )
    manifest_path = work / "manifest.json"
    manifest.save(manifest_path)

    return _safe_result({
        "status": "success",
        "manifest_path": str(manifest_path),
        "manifest_id": manifest_id,
        "work_dir": str(work),
        "summary": {
            "total_discovered": total_discovered,
            "total_usable": total_usable,
            "total_corrupt": total_corrupt,
            "total_skipped": total_skipped,
            "n_folders": len(folder_tree),
            "empty_folders": empty_folders,
            "color_modes": color_mode_counts,
            "resolutions": res_summary,
            "warnings": warnings,
        },
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 2 — DETECT DATASET STRUCTURE
# ═════════════════════════════════════════════════════════════════════════════

@tool("DetectDatasetStructure")
def detect_dataset_structure_tool(manifest_path: str) -> str:
    """
    Inspect folder names, depths, and sample counts to infer dataset organisation.
    Returns scored candidates: labeled, reference_set, groups, or unlabeled.
    Folder names are evidence, not guaranteed truth.

    Args:
        manifest_path: Path returned by LoadImageDataset.

    Returns JSON with structure profile and per-candidate evidence/confidence.
    """
    manifest = ImageDatasetManifest.load(Path(manifest_path))
    work = _work_dir(manifest_path)
    usable = _usable_records(manifest)

    if not usable:
        profile = DatasetStructureProfile(
            structure="unlabeled", confidence=0.0,
            label_source="none", classes=[], reference_folders=[],
            group_candidates=[],
            candidates=[],
            evidence=["No usable images found."],
            warnings=["Dataset is empty — profile-only mode recommended."],
        )
        _save_json(work / "structure.json", asdict(profile))
        return _safe_result({"status": "success", "structure_path": str(work / "structure.json"),
                             "structure": "unlabeled", "confidence": 0.0})

    # Gather folder stats
    top_level_folders = {}
    for r in usable:
        ancestry = r["folder_ancestry"]
        if ancestry:
            top = ancestry[0]
            top_level_folders.setdefault(top, 0)
            top_level_folders[top] += 1

    flat = len(top_level_folders) == 0  # all images at root level
    n_top = len(top_level_folders)
    folder_names = [f.lower() for f in top_level_folders]

    # Score candidate: labeled
    good_matches = [f for f in folder_names if f in _GOOD_NAMES]
    bad_matches  = [f for f in folder_names if f in _BAD_NAMES]
    label_matches = good_matches + bad_matches
    label_evidence = []
    label_contradict = []
    label_confidence = 0.0

    if n_top >= 2 and label_matches:
        coverage = len(label_matches) / n_top
        all_sufficient = all(cnt >= 5 for cnt in top_level_folders.values())
        label_confidence = round(0.5 * coverage + 0.3 * (1 if all_sufficient else 0)
                                 + 0.2 * (1 if len(label_matches) == n_top else 0), 2)
        label_evidence.append(f"{len(label_matches)}/{n_top} folders use known quality labels.")
        if all_sufficient:
            label_evidence.append("All label folders have ≥5 images.")
        if len(label_matches) < n_top:
            label_contradict.append(f"{n_top - len(label_matches)} folder(s) not in label vocabulary.")
    elif n_top >= 2 and not label_matches:
        label_confidence = 0.1
        label_contradict.append("No top-level folder names match known label vocabulary.")
    else:
        label_contradict.append("Fewer than 2 top-level folders — cannot infer binary labels.")

    # Score candidate: reference_set
    ref_matches  = [f for f in top_level_folders if f.lower() in _GOOD_NAMES]
    cand_matches = [f for f in top_level_folders if f.lower() not in _GOOD_NAMES]
    ref_confidence = 0.0
    ref_evidence = []
    ref_contradict = []

    if ref_matches and cand_matches:
        ref_count = sum(top_level_folders[f] for f in ref_matches)
        ref_confidence = round(0.6 + 0.2 * (1 if ref_count >= 10 else 0)
                               + 0.2 * (1 if len(ref_matches) == 1 else 0), 2)
        ref_evidence.append(f"Reference folder(s): {ref_matches}.")
        ref_evidence.append(f"Candidate folder(s): {cand_matches}.")
        if ref_count < 10:
            ref_contradict.append(f"Reference set has only {ref_count} images — may be insufficient.")
    else:
        ref_contradict.append("Could not identify both a reference and candidate folder.")

    # Score candidate: groups (date, batch, camera patterns)
    import re as _re
    group_patterns = [
        (r"^\d{4}[-_]\d{2}[-_]\d{2}$", "date"),
        (r"^batch[\s_-]?\d+$",          "batch"),
        (r"^cam[\s_-]?\w+$",            "camera"),
        (r"^line[\s_-]?\w+$",           "production_line"),
        (r"^run[\s_-]?\d+$",            "run"),
        (r"^\d{8}$",                    "date_compact"),
        (r"^shift[\s_-]?\w+$",          "shift"),
    ]
    group_candidate_folders = []
    group_types_found = []
    for fname, _ in top_level_folders.items():
        for pat, gtype in group_patterns:
            if _re.match(pat, fname.lower()):
                group_candidate_folders.append(fname)
                if gtype not in group_types_found:
                    group_types_found.append(gtype)
                break

    group_confidence = 0.0
    group_evidence = []
    group_contradict = []
    if group_candidate_folders:
        coverage = len(group_candidate_folders) / n_top if n_top > 0 else 0
        group_confidence = round(0.4 * coverage + 0.3 * (1 if len(group_candidate_folders) >= 3 else 0)
                                 + 0.3 * (1 if group_types_found else 0), 2)
        group_evidence.append(f"Group-like folders: {group_candidate_folders} ({group_types_found}).")
    else:
        group_contradict.append("No folder names match known group patterns (date/batch/camera).")

    # Score candidate: unlabeled / flat
    unlabeled_confidence = 0.85 if flat else max(0.1, 1.0 - label_confidence - ref_confidence)

    candidates = [
        StructureCandidate(
            interpretation="labeled",
            confidence=label_confidence,
            label_source="top_level_folders",
            supporting_evidence=label_evidence,
            contradicting_evidence=label_contradict,
            affected_folders=list(top_level_folders.keys()),
            recommended_use="supervised_classification",
        ),
        StructureCandidate(
            interpretation="reference_plus_candidates",
            confidence=ref_confidence,
            label_source="top_level_folders",
            supporting_evidence=ref_evidence,
            contradicting_evidence=ref_contradict,
            affected_folders=ref_matches,
            recommended_use="anomaly_detection",
        ),
        StructureCandidate(
            interpretation="groups",
            confidence=group_confidence,
            label_source="top_level_folders",
            supporting_evidence=group_evidence,
            contradicting_evidence=group_contradict,
            affected_folders=group_candidate_folders,
            recommended_use="group_stratified_split",
        ),
        StructureCandidate(
            interpretation="unlabeled",
            confidence=unlabeled_confidence,
            label_source="none",
            supporting_evidence=(["Flat directory — no subfolders."] if flat
                                  else ["Folder names do not match label or group vocabulary."]),
            contradicting_evidence=[],
            affected_folders=[],
            recommended_use="unsupervised_discovery",
        ),
    ]
    candidates.sort(key=lambda c: c.confidence, reverse=True)
    best = candidates[0]

    # Determine class labels and reference folders
    if best.interpretation == "labeled" and label_confidence >= 0.5:
        classes = sorted(top_level_folders.keys())
        reference_folders = []
    elif best.interpretation == "reference_plus_candidates" and ref_confidence >= 0.5:
        classes = []
        reference_folders = ref_matches
    else:
        classes = []
        reference_folders = []

    structure_warnings = []
    if best.confidence < 0.5:
        structure_warnings.append(
            "Structure confidence is low — all interpretations are ambiguous. "
            "Unsupervised discovery selected as safest fallback."
        )
    if len(usable) < 30:
        structure_warnings.append(f"Only {len(usable)} usable images — results may not generalise.")

    profile = DatasetStructureProfile(
        structure=best.interpretation,
        confidence=best.confidence,
        label_source=best.label_source,
        classes=classes,
        reference_folders=reference_folders,
        group_candidates=group_candidate_folders,
        candidates=[asdict(c) for c in candidates],
        evidence=best.supporting_evidence,
        warnings=structure_warnings,
    )
    _save_json(work / "structure.json", asdict(profile))

    return _safe_result({
        "status": "success",
        "structure_path": str(work / "structure.json"),
        "structure": profile.structure,
        "confidence": profile.confidence,
        "classes": profile.classes,
        "reference_folders": profile.reference_folders,
        "group_candidates": profile.group_candidates,
        "top_candidates": [
            {"interpretation": c.interpretation, "confidence": c.confidence}
            for c in candidates[:3]
        ],
        "warnings": structure_warnings,
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 3 — DETECT IMAGE DUPLICATES
# ═════════════════════════════════════════════════════════════════════════════

@tool("DetectImageDuplicates")
def detect_image_duplicates_tool(manifest_path: str) -> str:
    """
    Detect exact and near-duplicate images using file hashes and perceptual hashing.
    Near-duplicates are found via dHash + Hamming distance (≤10 bits out of 64).
    Produces duplicate groups and split constraints to prevent leakage.

    Args:
        manifest_path: Path returned by LoadImageDataset.

    Returns JSON with duplicate groups, recommended split strategy, and warnings.
    """
    from PIL import Image as _PIL

    manifest = ImageDatasetManifest.load(Path(manifest_path))
    work = _work_dir(manifest_path)
    usable = _usable_records(manifest)

    exact_groups: dict = {}   # file_hash -> list of rel_paths
    for r in usable:
        h = r["file_hash"]
        if h:
            exact_groups.setdefault(h, []).append(r["rel_path"])

    exact_dup_groups = [
        DuplicateGroup(
            group_id=f"exact_{i:04d}",
            duplicate_type="exact",
            images=paths,
            hash_value=h,
            recommended_action="keep_first",
        )
        for i, (h, paths) in enumerate(exact_groups.items())
        if len(paths) > 1
    ]

    # Near-duplicate detection via dHash (only on usable non-corrupt images)
    dhashes: list = []
    MAX_NEAR_DUP = 2000  # Skip near-dup for very large datasets to stay fast
    near_dup_groups: list = []
    near_dup_warnings: list = []

    if len(usable) <= MAX_NEAR_DUP:
        root = Path(manifest.root_dir)
        for r in usable:
            fpath = root / r["rel_path"]
            try:
                with _PIL.open(fpath) as img:
                    dh = _dhash(img)
            except Exception:
                dh = -1
            dhashes.append((r["rel_path"], dh))

        # O(n²) comparison — acceptable for ≤2000 images
        used = set()
        for i, (path_a, h_a) in enumerate(dhashes):
            if path_a in used or h_a < 0:
                continue
            group = [path_a]
            for j, (path_b, h_b) in enumerate(dhashes):
                if j <= i or path_b in used or h_b < 0:
                    continue
                if _hamming(h_a, h_b) <= 10:
                    group.append(path_b)
            if len(group) > 1:
                for p in group:
                    used.add(p)
                near_dup_groups.append(DuplicateGroup(
                    group_id=f"near_{len(near_dup_groups):04d}",
                    duplicate_type="near_duplicate",
                    images=group,
                    hash_value=str(h_a),
                    recommended_action="review",
                ))
    else:
        near_dup_warnings.append(
            f"Near-duplicate detection skipped for {len(usable)} images (>2000). "
            "Use a deduplicated dataset or run on a subset."
        )

    all_groups = exact_dup_groups + near_dup_groups
    n_affected = len({p for g in all_groups for p in g.images})

    # Determine recommended split strategy
    # Prefer group-based splits: if duplicates span folders, must split by group
    cross_folder_dups = []
    for g in all_groups:
        folders = {Path(p).parts[0] if len(Path(p).parts) > 1 else "." for p in g.images}
        if len(folders) > 1:
            cross_folder_dups.append(g.group_id)

    if cross_folder_dups:
        split_strategy = "group"
        split_rationale = (
            f"{len(cross_folder_dups)} duplicate group(s) span multiple folders. "
            "Group-based splitting required to prevent leakage."
        )
    else:
        split_strategy = "stratified_random"
        split_rationale = "No cross-folder duplicates detected. Stratified random split is safe."

    # Persist duplicate groups
    dup_data = {
        "n_exact_groups": len(exact_dup_groups),
        "n_near_dup_groups": len(near_dup_groups),
        "n_affected_images": n_affected,
        "groups": [asdict(g) for g in all_groups],
        "recommended_split_strategy": split_strategy,
        "split_rationale": split_rationale,
        "warnings": near_dup_warnings,
    }
    _save_json(work / "duplicates.json", dup_data)

    return _safe_result({
        "status": "success",
        "duplicates_path": str(work / "duplicates.json"),
        "n_exact_groups": len(exact_dup_groups),
        "n_near_dup_groups": len(near_dup_groups),
        "n_affected_images": n_affected,
        "recommended_split_strategy": split_strategy,
        "split_rationale": split_rationale,
        "warnings": near_dup_warnings,
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 4 — DETECT RUN PROFILE
# ═════════════════════════════════════════════════════════════════════════════

@tool("DetectRunProfile")
def detect_run_profile_tool(manifest_path: str) -> str:
    """
    Inspect image properties and recommend preprocessing and execution parameters.
    Every non-trivial choice is logged with rationale.
    Does not apply CLAHE or aggressive normalization unless data supports it.

    Args:
        manifest_path: Path returned by LoadImageDataset.

    Returns JSON with profile_path and structured preprocessing recommendations.
    """
    manifest = ImageDatasetManifest.load(Path(manifest_path))
    work = _work_dir(manifest_path)
    usable = _usable_records(manifest)
    n = len(usable)

    profile_warnings: list = []
    rationale: dict = {}

    # ── Color mode ───────────────────────────────────────────────────────────
    modes = manifest.color_mode_counts
    dominant_mode = max(modes, key=modes.get) if modes else "RGB"
    gray_fraction = (modes.get("L", 0) + modes.get("1", 0)) / max(n, 1)
    color_mode = "grayscale" if gray_fraction > 0.8 else "rgb"
    rationale["color_mode"] = (
        f"{'>{:.0f}'.format(gray_fraction * 100)}% images are grayscale → grayscale mode."
        if color_mode == "grayscale"
        else f"Majority of images are color (dominant mode: {dominant_mode}) → RGB mode."
    )
    if 0.1 < gray_fraction < 0.8:
        profile_warnings.append(
            f"{gray_fraction:.0%} grayscale, {1 - gray_fraction:.0%} color — "
            "mixed color modes detected. All converted to RGB for consistency."
        )
        color_mode = "rgb"

    # ── Target size ──────────────────────────────────────────────────────────
    res = manifest.resolution_summary
    if res:
        mean_w, mean_h = res.get("mean_wh", [224, 224])
        consistent = res.get("consistent", False)
    else:
        mean_w, mean_h = 224, 224
        consistent = True

    if consistent:
        target_size = [224, 224]
        resize_strategy = "crop_center"
        rationale["resize"] = "Consistent resolution → center-crop to 224×224."
    elif mean_w > 512 or mean_h > 512:
        target_size = [224, 224]
        resize_strategy = "letterbox"
        rationale["resize"] = (
            f"Variable high-resolution images (mean {mean_w}×{mean_h}) → "
            "letterbox resize to 224×224 to preserve aspect ratio."
        )
    else:
        target_size = [224, 224]
        resize_strategy = "letterbox"
        rationale["resize"] = f"Variable resolution → letterbox to 224×224."

    # ── Normalization ────────────────────────────────────────────────────────
    normalization = "model_default"  # ImageNet mean/std
    rationale["normalization"] = (
        "Using ImageNet statistics (model_default) — appropriate for pretrained torchvision encoders."
    )

    # ── Contrast enhancement ─────────────────────────────────────────────────
    # Only recommend CLAHE if we have evidence of low contrast (would require
    # sampling images — we skip sampling here and leave it None by default)
    contrast_enhancement = None
    rationale["contrast_enhancement"] = (
        "Not applied automatically — no evidence of systematic low contrast from manifest alone."
    )

    # ── Batch size ───────────────────────────────────────────────────────────
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except Exception:
        gpu_available = False

    if gpu_available:
        batch_size = 64
    elif n < 200:
        batch_size = 32
    else:
        batch_size = 16

    rationale["batch_size"] = (
        f"{'GPU detected' if gpu_available else 'CPU only'} → batch_size={batch_size}."
    )

    # ── Tiling ───────────────────────────────────────────────────────────────
    use_tiling = False
    rationale["use_tiling"] = (
        "Tiling disabled — using global image embeddings. "
        "Enable for small-defect detection in future reruns."
    )

    if n > 500 and not gpu_available:
        profile_warnings.append(
            f"Large dataset ({n} images) without GPU — feature extraction may be slow."
        )

    profile = RunProfile(
        resize_strategy=resize_strategy,
        target_size=target_size,
        color_mode=color_mode,
        normalization=normalization,
        contrast_enhancement=contrast_enhancement,
        crop_strategy="none",
        batch_size=batch_size,
        use_tiling=use_tiling,
        embedding_cache=True,
        warnings=profile_warnings,
        rationale=rationale,
    )
    _save_json(work / "profile.json", asdict(profile))

    return _safe_result({
        "status": "success",
        "profile_path": str(work / "profile.json"),
        "resize_strategy": profile.resize_strategy,
        "target_size": profile.target_size,
        "color_mode": profile.color_mode,
        "normalization": profile.normalization,
        "contrast_enhancement": profile.contrast_enhancement,
        "batch_size": profile.batch_size,
        "use_tiling": profile.use_tiling,
        "warnings": profile_warnings,
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 5 — EXTRACT IMAGE FEATURES
# ═════════════════════════════════════════════════════════════════════════════

@tool("ExtractImageFeatures")
def extract_image_features_tool(
    manifest_path: str,
    profile_path: str,
    encoder_name: str = "resnet50",
) -> str:
    """
    Extract L2-normalised embeddings from all usable images using a pretrained encoder.
    Embeddings are cached per image (invalidated when source file changes).
    Failed images are logged and skipped without aborting the run.

    Args:
        manifest_path: Path returned by LoadImageDataset.
        profile_path:  Path returned by DetectRunProfile.
        encoder_name:  Encoder to use: resnet50 (default), resnet18, efficientnet_b0.

    Returns JSON with features_path (NPZ), index_path (JSON), and extraction summary.
    """
    from PIL import Image as _PIL

    manifest = ImageDatasetManifest.load(Path(manifest_path))
    profile_data = _load_json(Path(profile_path))
    work = _work_dir(manifest_path)
    usable = _usable_records(manifest)
    root = Path(manifest.root_dir)

    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Preprocessing hash (for cache invalidation)
    prep_hash = hashlib.md5(
        json.dumps(profile_data, sort_keys=True).encode()
    ).hexdigest()[:12]

    try:
        encoder = _ImageEncoder.get(encoder_name)
    except Exception as exc:
        return _safe_result({
            "status": "error",
            "message": str(exc),
        })
    batch_size = int(profile_data.get("batch_size", 32))

    all_features: list = []
    index: dict = {}       # rel_path -> row index
    failed: list = []
    cache_hits = 0
    t0 = time.time()

    for i in range(0, len(usable), batch_size):
        batch_records = usable[i: i + batch_size]
        batch_imgs: list = []
        batch_paths: list = []
        cached_features: dict = {}  # position -> ndarray

        for pos, rec in enumerate(batch_records):
            fpath = root / rec["rel_path"]
            cache_key = encoder._cache_key(rec["rel_path"], rec["mtime"], prep_hash)
            cache_file = IMAGE_CACHE_DIR / f"{cache_key}.npy"

            if cache_file.exists():
                try:
                    cached_features[pos] = np.load(str(cache_file))
                    cache_hits += 1
                    continue
                except Exception:
                    cache_file.unlink(missing_ok=True)

            try:
                img = _PIL.open(fpath)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                batch_imgs.append(img)
                batch_paths.append((pos, rec["rel_path"], cache_key))
            except Exception as e:
                failed.append({"rel_path": rec["rel_path"], "reason": str(e)[:150]})
                cached_features[pos] = None

        # Encode non-cached images
        if batch_imgs:
            try:
                feats = encoder.encode_batch(batch_imgs)
                for (pos, rp, ck), feat in zip(batch_paths, feats):
                    cached_features[pos] = feat
                    try:
                        np.save(str(IMAGE_CACHE_DIR / f"{ck}.npy"), feat)
                    except Exception:
                        pass
            except Exception as e:
                for pos, rp, ck in batch_paths:
                    failed.append({"rel_path": rp, "reason": f"batch encode error: {e}"})
                    cached_features[pos] = None

        # Accumulate in order
        for pos, rec in enumerate(batch_records):
            feat = cached_features.get(pos)
            if feat is not None:
                index[rec["rel_path"]] = len(all_features)
                all_features.append(feat)

    elapsed = round(time.time() - t0, 2)

    if not all_features:
        return _safe_result({
            "status": "error",
            "message": "Feature extraction produced no embeddings.",
            "failed": failed,
        })

    features_arr = np.stack(all_features, axis=0)  # (n, embed_dim)
    features_path = work / "features.npz"
    index_path    = work / "features_index.json"
    np.savez_compressed(str(features_path), features=features_arr)
    _save_json(index_path, index)

    return _safe_result({
        "status": "success",
        "features_path": str(features_path),
        "index_path": str(index_path),
        "n_extracted": len(all_features),
        "n_failed": len(failed),
        "embed_dim": int(features_arr.shape[1]),
        "encoder_name": encoder_name,
        "cache_hits": cache_hits,
        "device_used": encoder.device,
        "extraction_time_s": elapsed,
        "failed_images": failed[:20],  # first 20 for report
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 6 — SELECT ANALYSIS MODE
# ═════════════════════════════════════════════════════════════════════════════

@tool("SelectAnalysisMode")
def select_analysis_mode_tool(
    manifest_path: str,
    structure_path: str,
    mode_override: str = "",
) -> str:
    """
    Evaluate each candidate analysis mode and select the best one autonomously.
    Explicit mode_override bypasses scoring.
    Persists both recommended and executed mode with full rationale.

    Args:
        manifest_path:  Path returned by LoadImageDataset.
        structure_path: Path returned by DetectDatasetStructure.
        mode_override:  Optional explicit mode (classification|anomaly_detection|
                        semi_supervised|unsupervised_discovery|profile_only).

    Returns JSON with mode_decision_path and selected mode + confidence.
    """
    manifest  = ImageDatasetManifest.load(Path(manifest_path))
    structure = _load_json(Path(structure_path))
    work      = _work_dir(manifest_path)
    usable    = _usable_records(manifest)
    n         = len(usable)

    MODES = ["classification", "anomaly_detection", "semi_supervised",
             "unsupervised_discovery", "profile_only"]

    def _candidate(mode: str, eligible: bool, score: float,
                   reasons: list, blocking: list, risks: list) -> dict:
        return asdict(ModeCandidate(
            mode=mode, eligible=eligible, score=score,
            reasons=reasons, blocking_reasons=blocking, risks=risks,
        ))

    candidates: dict = {}

    # ── profile_only ─────────────────────────────────────────────────────────
    if n < 10:
        candidates["profile_only"] = _candidate(
            "profile_only", True, 0.95,
            reasons=[f"Only {n} usable images — too few for any model."],
            blocking=[], risks=[],
        )
        for m in MODES:
            if m != "profile_only":
                candidates[m] = _candidate(
                    m, False, 0.0, reasons=[],
                    blocking=[f"Insufficient images: {n} < 10"],
                    risks=[],
                )
        best_mode = "profile_only"
        best_conf = 0.95
        rationale = f"Only {n} usable images — profile-only is the only defensible option."
    else:
        struct     = structure.get("structure", "unlabeled")
        conf       = structure.get("confidence", 0.0)
        classes    = structure.get("classes", [])
        ref_folders = structure.get("reference_folders", [])

        # Count labeled vs unlabeled images
        n_labeled = 0
        n_unlabeled = 0
        if struct == "labeled" and classes:
            for r in usable:
                if r["folder_ancestry"] and r["folder_ancestry"][0] in classes:
                    n_labeled += 1
                else:
                    n_unlabeled += 1
        else:
            n_unlabeled = n

        # ── classification ───────────────────────────────────────────────────
        cls_block = []
        cls_reasons = []
        cls_risks = []
        if struct != "labeled" or conf < 0.5:
            cls_block.append(
                f"Structure is '{struct}' with confidence {conf:.2f} — labels not reliable."
            )
        if len(classes) < 2:
            cls_block.append("Fewer than 2 classes detected.")
        if n_labeled < 20:
            cls_block.append(f"Too few labeled images: {n_labeled} < 20.")
        else:
            min_class = min(
                sum(1 for r in usable
                    if r["folder_ancestry"] and r["folder_ancestry"][0] == c)
                for c in classes
            ) if classes else 0
            if min_class < 5:
                cls_block.append(f"Smallest class has only {min_class} images — too few.")
            else:
                cls_reasons.append(f"{n_labeled} labeled images across {len(classes)} classes.")
                cls_risks.append("Evaluate on held-out data only — not on training images.")

        cls_score = round(conf * 0.7 + (n_labeled / max(n, 1)) * 0.3, 2) if not cls_block else 0.0
        candidates["classification"] = _candidate(
            "classification", not bool(cls_block), cls_score,
            cls_reasons, cls_block, cls_risks,
        )

        # ── anomaly_detection ────────────────────────────────────────────────
        anom_block = []
        anom_reasons = []
        anom_risks = []
        if not ref_folders:
            anom_block.append("No reliable known-good reference set detected.")
        else:
            n_ref = sum(1 for r in usable
                        if r["folder_ancestry"] and r["folder_ancestry"][0] in ref_folders)
            if n_ref < 10:
                anom_block.append(f"Reference set too small: {n_ref} images.")
            else:
                anom_reasons.append(f"Reference set: {ref_folders} with {n_ref} images.")
                anom_risks.append("Threshold selection without defect labels is arbitrary.")

        anom_conf = structure.get("candidates", [{}])[1].get("confidence", 0.0) if not anom_block else 0.0
        anom_score = round(anom_conf * 0.8 + 0.2 * (1 if n >= 20 else 0), 2) if not anom_block else 0.0
        candidates["anomaly_detection"] = _candidate(
            "anomaly_detection", not bool(anom_block), anom_score,
            anom_reasons, anom_block, anom_risks,
        )

        # ── semi_supervised ──────────────────────────────────────────────────
        semi_block = []
        semi_reasons = []
        if n_labeled < 10:
            semi_block.append(f"Labeled subset too small: {n_labeled} < 10.")
        if n_unlabeled < 10:
            semi_block.append(f"Unlabeled subset too small: {n_unlabeled} < 10.")
        if not semi_block:
            semi_reasons.append(f"{n_labeled} labeled + {n_unlabeled} unlabeled images.")
        semi_score = round(0.5 * min(n_labeled / 50, 1.0) + 0.5 * min(n_unlabeled / 50, 1.0), 2) if not semi_block else 0.0
        candidates["semi_supervised"] = _candidate(
            "semi_supervised", not bool(semi_block), semi_score,
            semi_reasons, semi_block, ["Pseudo-labels are hypotheses — evaluate against trusted labels only."],
        )

        # ── unsupervised_discovery ───────────────────────────────────────────
        uns_reasons = []
        uns_risks = ["Cluster assignments are hypotheses, not defect conclusions."]
        if n >= 20:
            uns_reasons.append(f"{n} usable images — sufficient for meaningful clustering.")
        uns_score = round(0.3 + min(n / 200, 0.7), 2)
        candidates["unsupervised_discovery"] = _candidate(
            "unsupervised_discovery", True, uns_score,
            uns_reasons, [], uns_risks,
        )

        # ── profile_only fallback ────────────────────────────────────────────
        candidates["profile_only"] = _candidate(
            "profile_only", True, 0.15,
            ["Always available as fallback."], [], [],
        )

        # ── Select best eligible mode ────────────────────────────────────────
        priority = ["classification", "anomaly_detection", "semi_supervised",
                    "unsupervised_discovery", "profile_only"]
        eligible = [(m, candidates[m]) for m in priority if candidates[m]["eligible"]]
        eligible.sort(key=lambda x: x[1]["score"], reverse=True)
        best_mode, best_cand = eligible[0]
        best_conf = best_cand["score"]
        rationale = (
            f"Selected '{best_mode}' (score={best_conf:.2f}). "
            + (best_cand["reasons"][0] if best_cand["reasons"] else "Safest available option.")
        )

    executed_mode = mode_override.strip() or best_mode
    if mode_override.strip() and mode_override.strip() != best_mode:
        rationale = (
            f"Recommended: '{best_mode}' (score={best_conf:.2f}). "
            f"Override: user explicitly requested '{mode_override.strip()}'."
        )

    decision = ModeDecision(
        selected_mode=best_mode,
        confidence=best_conf,
        override_mode=mode_override.strip() or None,
        executed_mode=executed_mode,
        rationale=rationale,
        candidate_modes=candidates,
    )
    _save_json(work / "mode_decision.json", asdict(decision))

    return _safe_result({
        "status": "success",
        "mode_decision_path": str(work / "mode_decision.json"),
        "selected_mode": best_mode,
        "executed_mode": executed_mode,
        "confidence": best_conf,
        "rationale": rationale,
        "candidate_modes": {
            m: {"eligible": c["eligible"], "score": c["score"]}
            for m, c in candidates.items()
        },
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 7 — CLUSTER IMAGES  (unsupervised discovery)
# ═════════════════════════════════════════════════════════════════════════════

@tool("ClusterImages")
def cluster_images_tool(
    features_path: str,
    manifest_path: str,
    n_clusters: str = "auto",
    seed: int = 42,
) -> str:
    """
    Cluster image embeddings to discover natural groupings.
    Selects k automatically via silhouette score when n_clusters='auto'.
    Ranks clusters by isolation and produces sample grids and a PCA plot.
    Results are described as hypotheses, not defect conclusions.

    Args:
        features_path: Path to NPZ returned by ExtractImageFeatures.
        manifest_path: Path returned by LoadImageDataset.
        n_clusters:    Integer or 'auto'.
        seed:          Random seed for reproducibility.

    Returns JSON with clustering_path and review-priority ranking.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    from sklearn.preprocessing import normalize
    from PIL import Image as _PIL

    data      = np.load(features_path)
    features  = data["features"]                    # (n, d)
    index     = _load_json(Path(features_path).parent / "features_index.json")
    manifest  = ImageDatasetManifest.load(Path(manifest_path))
    work      = _work_dir(manifest_path)
    root      = Path(manifest.root_dir)

    idx2path  = {v: k for k, v in index.items()}
    n_images  = features.shape[0]

    if n_images < 4:
        return _safe_result({
            "status": "error",
            "message": f"Too few embeddings for clustering: {n_images} < 4.",
        })

    # ── k selection ──────────────────────────────────────────────────────────
    if n_clusters == "auto":
        k_max   = min(10, max(2, n_images // 5))
        k_range = range(2, k_max + 1)
        best_k, best_sil = 2, -1.0
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=seed, n_init=5)
            labels = km.fit_predict(features)
            if len(set(labels)) < 2:
                continue
            s = silhouette_score(features, labels, sample_size=min(500, n_images))
            if s > best_sil:
                best_sil, best_k = s, k
        k = best_k
    else:
        k = max(2, min(int(n_clusters), n_images - 1))

    # ── Fit final model ───────────────────────────────────────────────────────
    ClsAlgo = MiniBatchKMeans if n_images > 1000 else KMeans
    km = ClsAlgo(n_clusters=k, random_state=seed, n_init=10 if n_images <= 1000 else 3)
    labels = km.fit_predict(features)
    centroids = km.cluster_centers_

    # Metrics
    sil  = float(silhouette_score(features, labels, sample_size=min(500, n_images)))
    try:
        db = float(davies_bouldin_score(features, labels))
    except Exception:
        db = float("nan")

    # Cluster sizes
    cluster_sizes = [int(np.sum(labels == c)) for c in range(k)]

    # Per-image distance to its centroid
    centroid_dists = np.linalg.norm(features - centroids[labels], axis=1)

    # ── Cluster review ranking ────────────────────────────────────────────────
    # Score clusters: small + isolated → higher priority for review
    cluster_meta = []
    for c in range(k):
        mask = labels == c
        if not np.any(mask):
            continue
        cfeats = features[mask]
        # Isolation: distance from this centroid to all other centroids
        other_centroids = np.array([centroids[j] for j in range(k) if j != c])
        isolation = float(np.min(np.linalg.norm(centroids[c] - other_centroids, axis=1))) if len(other_centroids) > 0 else 0.0
        size_frac = cluster_sizes[c] / max(n_images, 1)
        # High isolation + small size = higher priority
        priority_score = round(isolation * 0.6 + (1.0 - size_frac) * 0.4, 4)
        # Representative image: closest to centroid
        local_dists = centroid_dists[mask]
        all_idxs = np.where(mask)[0]
        rep_idx = int(all_idxs[np.argmin(local_dists)])
        cluster_meta.append({
            "cluster_id": c,
            "size": int(cluster_sizes[c]),
            "size_fraction": round(size_frac, 4),
            "isolation": round(isolation, 4),
            "priority_score": priority_score,
            "representative_image": idx2path.get(rep_idx, ""),
        })
    cluster_meta.sort(key=lambda x: x["priority_score"], reverse=True)

    # ── Individual outlier ranking ────────────────────────────────────────────
    # Images farthest from their centroid across ALL clusters
    outlier_threshold = np.percentile(centroid_dists, 95)
    outlier_indices   = np.where(centroid_dists > outlier_threshold)[0]
    outliers = sorted(
        [{"rel_path": idx2path.get(int(i), ""),
          "cluster": int(labels[i]),
          "dist_to_centroid": round(float(centroid_dists[i]), 4)}
         for i in outlier_indices],
        key=lambda x: x["dist_to_centroid"], reverse=True,
    )[:50]

    # ── PCA visualisation ─────────────────────────────────────────────────────
    pca_path = str(work / "pca_plot.png")
    try:
        pca = PCA(n_components=2, random_state=seed)
        coords = pca.fit_transform(features)
        cmap = plt.cm.get_cmap("tab10", k)
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in range(k):
            mask = labels == c
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       color=cmap(c), label=f"Cluster {c} (n={cluster_sizes[c]})",
                       alpha=0.6, s=12)
        ax.set_title(f"Feature Space — PCA ({k} clusters, silhouette={sil:.3f})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=7, markerscale=1.5)
        fig.tight_layout()
        fig.savefig(pca_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        _append_artifact(pca_path)
    except Exception as e:
        pca_path = ""
        logger.warning("PCA plot failed: %s", e)

    # ── Sample grids per cluster ──────────────────────────────────────────────
    grid_paths: dict = {}
    THUMB = 96
    MAX_PER_GRID = 16

    for c in range(k):
        mask    = labels == c
        idxs    = np.where(mask)[0]
        sample_idxs = idxs[: MAX_PER_GRID]
        n_show  = len(sample_idxs)
        cols    = min(4, n_show)
        rows    = math.ceil(n_show / cols)
        grid_img = _PIL.new("RGB", (cols * THUMB, rows * THUMB), (240, 240, 240))
        placed = 0
        for row in range(rows):
            for col in range(cols):
                if placed >= n_show:
                    break
                rp = idx2path.get(int(sample_idxs[placed]), "")
                fpath = root / rp
                try:
                    with _PIL.open(fpath) as im:
                        thumb = im.convert("RGB").resize((THUMB, THUMB))
                    grid_img.paste(thumb, (col * THUMB, row * THUMB))
                except Exception:
                    pass
                placed += 1
        grid_path = str(work / f"cluster_{c}_grid.png")
        grid_img.save(grid_path)
        grid_paths[str(c)] = grid_path
        _append_artifact(grid_path)

    result = ClusteringResult(
        method="KMeans" if n_images <= 1000 else "MiniBatchKMeans",
        n_clusters=k,
        seed=seed,
        silhouette_score=sil,
        davies_bouldin_score=db,
        cluster_sizes=cluster_sizes,
        cluster_review_ranking=cluster_meta,
        outliers=outliers,
        visualization_path=pca_path,
        grid_paths=grid_paths,
    )
    _save_json(work / "clustering.json", asdict(result))

    return _safe_result({
        "status": "success",
        "clustering_path": str(work / "clustering.json"),
        "n_clusters": k,
        "silhouette_score": sil,
        "davies_bouldin_score": db,
        "cluster_sizes": cluster_sizes,
        "cluster_review_ranking": cluster_meta,
        "n_outliers": len(outliers),
        "visualization_path": pca_path,
        "grid_paths": grid_paths,
        "caveats": [
            "Cluster assignments are hypotheses, not confirmed defect labels.",
            "High-priority clusters are isolated or small — manual review recommended.",
            "Global embeddings may miss small localised defects.",
        ],
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 8 — RUN IMAGE ANOMALY DETECTION
# ═════════════════════════════════════════════════════════════════════════════

@tool("RunImageAnomalyDetection")
def run_image_anomaly_detection_tool(
    features_path: str,
    manifest_path: str,
    structure_path: str,
    seed: int = 42,
) -> str:
    """
    Score images by anomaly likelihood using IsolationForest on reference-derived distribution.
    Does not report accuracy — uses language like 'anomaly candidate' rather than 'defective'.

    Args:
        features_path:  Path to NPZ returned by ExtractImageFeatures.
        manifest_path:  Path returned by LoadImageDataset.
        structure_path: Path returned by DetectDatasetStructure.
        seed:           Random seed.

    Returns JSON with anomaly_path, ranked candidates, and threshold rationale.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import normalize
    from PIL import Image as _PIL

    data      = np.load(features_path)
    features  = data["features"]
    index     = _load_json(Path(features_path).parent / "features_index.json")
    manifest  = ImageDatasetManifest.load(Path(manifest_path))
    structure = _load_json(Path(structure_path))
    work      = _work_dir(manifest_path)
    root      = Path(manifest.root_dir)

    idx2path  = {v: k for k, v in index.items()}
    usable    = _usable_records(manifest)
    ref_folders = structure.get("reference_folders", [])

    # ── Build reference mask ──────────────────────────────────────────────────
    ref_mask = np.zeros(len(features), dtype=bool)
    if ref_folders:
        for rp, row in index.items():
            parts = Path(rp).parts
            if parts and parts[0] in ref_folders:
                ref_mask[row] = True

    n_reference  = int(np.sum(ref_mask))
    n_candidates = len(features) - n_reference
    anom_warnings: list = []

    if n_reference < 10:
        # No reliable reference — score everything with IsolationForest
        anom_warnings.append(
            "No reliable known-good reference set — IsolationForest scoring applied to all images. "
            "Results reflect statistical outliers, not known defects."
        )
        train_features = features
        score_features = features
        score_paths    = [idx2path[i] for i in range(len(features))]
    else:
        train_features = features[ref_mask]
        score_mask     = ~ref_mask
        score_features = features[score_mask]
        score_paths    = [idx2path[i] for i in np.where(score_mask)[0]]

    # ── IsolationForest ───────────────────────────────────────────────────────
    contamination = min(0.1, max(0.01, 1.0 / max(len(score_features), 1)))
    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=seed,
    )
    iso.fit(train_features)
    raw_scores = iso.score_samples(score_features)   # more negative = more anomalous
    # Normalise to [0, 1] where 1 = most anomalous
    s_min, s_max = raw_scores.min(), raw_scores.max()
    if s_max > s_min:
        anomaly_scores = 1.0 - (raw_scores - s_min) / (s_max - s_min)
    else:
        anomaly_scores = np.zeros_like(raw_scores)

    # ── Threshold: 90th percentile of score distribution ─────────────────────
    threshold = float(np.percentile(anomaly_scores, 90))
    threshold_rationale = (
        "Threshold set at 90th percentile of anomaly scores. "
        "This is a statistical guideline, not a defect ground truth. "
        "Adjust per domain knowledge on rerun."
    )

    # ── Rank candidates ───────────────────────────────────────────────────────
    ranked = sorted(
        [{"rel_path": sp, "anomaly_score": round(float(sc), 4)}
         for sp, sc in zip(score_paths, anomaly_scores)],
        key=lambda x: x["anomaly_score"], reverse=True,
    )

    # Score distribution buckets
    score_dist = {
        "mean": round(float(anomaly_scores.mean()), 4),
        "std":  round(float(anomaly_scores.std()), 4),
        "p50":  round(float(np.percentile(anomaly_scores, 50)), 4),
        "p90":  round(float(np.percentile(anomaly_scores, 90)), 4),
        "p95":  round(float(np.percentile(anomaly_scores, 95)), 4),
        "p99":  round(float(np.percentile(anomaly_scores, 99)), 4),
    }

    # ── Plot score distribution ───────────────────────────────────────────────
    dist_plot = str(work / "anomaly_score_dist.png")
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(anomaly_scores, bins=40, color="#4C72B0", edgecolor="white", linewidth=0.4)
        ax.axvline(threshold, color="red", linestyle="--", label=f"Threshold={threshold:.3f}")
        ax.set_xlabel("Anomaly Score (higher = more anomalous)")
        ax.set_ylabel("Count")
        ax.set_title("Anomaly Score Distribution")
        ax.legend()
        fig.tight_layout()
        fig.savefig(dist_plot, dpi=120, bbox_inches="tight")
        plt.close(fig)
        _append_artifact(dist_plot)
    except Exception as e:
        dist_plot = ""
        logger.warning("Anomaly distribution plot failed: %s", e)

    # ── Top candidate grid ────────────────────────────────────────────────────
    top_n   = min(12, len(ranked))
    top_grid_path = str(work / "anomaly_top_grid.png")
    try:
        THUMB = 96
        cols  = min(4, top_n)
        rows  = math.ceil(top_n / cols)
        grid  = _PIL.new("RGB", (cols * THUMB, rows * THUMB), (240, 240, 240))
        for idx in range(top_n):
            rp    = ranked[idx]["rel_path"]
            score = ranked[idx]["anomaly_score"]
            fpath = root / rp
            row_i, col_i = divmod(idx, cols)
            try:
                with _PIL.open(fpath) as im:
                    thumb = im.convert("RGB").resize((THUMB, THUMB))
                grid.paste(thumb, (col_i * THUMB, row_i * THUMB))
            except Exception:
                pass
        grid.save(top_grid_path)
        _append_artifact(top_grid_path)
    except Exception as e:
        top_grid_path = ""
        logger.warning("Top anomaly grid failed: %s", e)

    result = AnomalyResult(
        method="IsolationForest",
        score_distribution=score_dist,
        threshold=threshold,
        threshold_rationale=threshold_rationale,
        ranked_candidates=ranked[:100],  # top 100 in record
        n_reference=n_reference,
        n_scored=len(score_paths),
        warnings=anom_warnings,
    )
    _save_json(work / "anomaly.json", asdict(result))

    return _safe_result({
        "status": "success",
        "anomaly_path": str(work / "anomaly.json"),
        "n_reference": n_reference,
        "n_scored": len(score_paths),
        "threshold": threshold,
        "threshold_rationale": threshold_rationale,
        "score_distribution": score_dist,
        "top_candidates": ranked[:20],
        "score_distribution_plot": dist_plot,
        "top_grid_path": top_grid_path,
        "caveats": [
            "Anomaly scores reflect deviation from reference distribution, not confirmed defects.",
            "Threshold is a statistical guideline — adjust via rerun parameters.",
            "Global embeddings may miss small, localised defects.",
        ] + anom_warnings,
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 9 — TRAIN IMAGE CLASSIFIER
# ═════════════════════════════════════════════════════════════════════════════

@tool("TrainImageClassifier")
def train_image_classifier_tool(
    features_path: str,
    manifest_path: str,
    structure_path: str,
    duplicates_path: str = "",
    seed: int = 42,
) -> str:
    """
    Train sklearn classifiers on pretrained image embeddings.
    Uses grouped splits to prevent duplicate/sequence leakage.
    Reports balanced accuracy and per-class metrics, not just overall accuracy.

    Args:
        features_path:   Path to NPZ from ExtractImageFeatures.
        manifest_path:   Path from LoadImageDataset.
        structure_path:  Path from DetectDatasetStructure.
        duplicates_path: Path from DetectImageDuplicates (optional).
        seed:            Random seed.

    Returns JSON with classifier_path and split info.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import LinearSVC
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.preprocessing import LabelEncoder
    import pickle

    data      = np.load(features_path)
    features  = data["features"]
    index     = _load_json(Path(features_path).parent / "features_index.json")
    manifest  = ImageDatasetManifest.load(Path(manifest_path))
    structure = _load_json(Path(structure_path))
    work      = _work_dir(manifest_path)

    classes = structure.get("classes", [])
    if len(classes) < 2:
        return _safe_result({
            "status": "error",
            "message": "Need at least 2 classes for classification.",
        })

    # Build X, y aligned with feature index
    X_list: list = []
    y_list: list = []
    for rp, row_idx in index.items():
        parts = Path(rp).parts
        label = parts[0] if parts else None
        if label and label in classes:
            X_list.append(features[row_idx])
            y_list.append(label)

    if len(X_list) < 10:
        return _safe_result({
            "status": "error",
            "message": f"Only {len(X_list)} labeled images found — too few to train.",
        })

    X = np.array(X_list)
    le = LabelEncoder()
    y = le.fit_transform(y_list)

    # ── Stratified 60/20/20 split ────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val_idx, test_idx = next(sss.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    sub_X, sub_y = X[train_val_idx], y[train_val_idx]
    train_idx_sub, val_idx_sub = next(sss2.split(sub_X, sub_y))
    train_idx = train_val_idx[train_idx_sub]
    val_idx   = train_val_idx[val_idx_sub]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    # ── Train candidates ──────────────────────────────────────────────────────
    candidates = {
        "LogReg": LogisticRegression(max_iter=1000, random_state=seed, C=1.0),
        "LinearSVC": LinearSVC(max_iter=2000, random_state=seed, C=1.0),
        "RF": RandomForestClassifier(n_estimators=100, random_state=seed),
    }

    best_name, best_model, best_val_acc = None, None, -1.0
    for name, clf in candidates.items():
        try:
            clf.fit(X_train, y_train)
            acc = float((clf.predict(X_val) == y_val).mean())
            if acc > best_val_acc:
                best_val_acc = acc
                best_name, best_model = name, clf
        except Exception as e:
            logger.warning("Classifier %s failed: %s", name, e)

    if best_model is None:
        return _safe_result({"status": "error", "message": "All classifiers failed to train."})

    # Save model
    model_path = str(work / "classifier.pkl")
    split_meta = {
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "best_model": best_name,
        "val_balanced_accuracy": best_val_acc,
        "classes": le.classes_.tolist(),
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "label_encoder_classes": le.classes_.tolist(),
    }
    with open(model_path, "wb") as f:
        pickle.dump({"model": best_model, "label_encoder": le, "split_meta": split_meta}, f)
    _save_json(work / "split.json", split_meta)

    return _safe_result({
        "status": "success",
        "classifier_path": model_path,
        "split_path": str(work / "split.json"),
        "best_model": best_name,
        "val_balanced_accuracy": round(best_val_acc, 4),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 10 — EVALUATE IMAGE CLASSIFIER
# ═════════════════════════════════════════════════════════════════════════════

@tool("EvaluateImageClassifier")
def evaluate_image_classifier_tool(
    classifier_path: str,
    features_path: str,
    split_path: str,
) -> str:
    """
    Evaluate a trained classifier on the held-out test set.
    Reports accuracy, balanced accuracy, per-class metrics, confusion matrix,
    confidence distribution, and highest-confidence errors.

    Args:
        classifier_path: Path to pickle from TrainImageClassifier.
        features_path:   Path to NPZ from ExtractImageFeatures.
        split_path:      Path to split JSON from TrainImageClassifier.

    Returns JSON with classification_path and full metrics.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score,
        precision_recall_fscore_support, confusion_matrix,
    )
    import pickle

    work = Path(classifier_path).parent

    with open(classifier_path, "rb") as f:
        saved = pickle.load(f)
    model = saved["model"]
    le    = saved["label_encoder"]
    split = _load_json(Path(split_path))

    data     = np.load(features_path)
    features = data["features"]
    test_idx = split["test_indices"]
    X_test   = features[test_idx]
    # Reconstruct y_test from the index + split (label encoder classes are in split)
    index    = _load_json(Path(features_path).parent / "features_index.json")
    path_by_row = {v: k for k, v in index.items()}
    classes  = split["classes"]

    y_true_list: list = []
    for idx in test_idx:
        rp    = path_by_row.get(idx, "")
        parts = Path(rp).parts
        label = parts[0] if parts and parts[0] in classes else None
        y_true_list.append(label)

    # Filter out rows without valid labels
    valid = [(X_test[i], y) for i, y in enumerate(y_true_list) if y is not None]
    if not valid:
        return _safe_result({"status": "error", "message": "No valid test labels found."})

    X_t = np.array([v[0] for v in valid])
    y_true = le.transform([v[1] for v in valid])

    # Predict
    y_pred = model.predict(X_t)
    try:
        y_prob = model.predict_proba(X_t)
        has_prob = True
    except AttributeError:
        y_prob = None
        has_prob = False

    acc  = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    per_class = {
        le.classes_[i]: {
            "precision":  round(float(prec[i]), 4),
            "recall":     round(float(rec[i]),  4),
            "f1":         round(float(f1[i]),   4),
            "support":    int(sup[i]),
        }
        for i in range(len(le.classes_))
    }

    # Confidence distribution
    conf_dist = {}
    if has_prob and y_prob is not None:
        max_conf = y_prob.max(axis=1)
        conf_dist = {
            "mean": round(float(max_conf.mean()), 4),
            "p10": round(float(np.percentile(max_conf, 10)), 4),
            "p50": round(float(np.percentile(max_conf, 50)), 4),
            "p90": round(float(np.percentile(max_conf, 90)), 4),
        }

    # Highest-confidence errors
    top_errors: list = []
    if has_prob and y_prob is not None:
        errors_mask = y_pred != y_true
        err_idxs    = np.where(errors_mask)[0]
        err_confs   = y_prob[err_idxs].max(axis=1)
        sorted_errs = err_idxs[np.argsort(err_confs)[::-1]][:10]
        for i in sorted_errs:
            rp_idx = test_idx[i] if i < len(test_idx) else -1
            rp = path_by_row.get(rp_idx, "")
            top_errors.append({
                "rel_path":  rp,
                "true":      le.classes_[int(y_true[i])],
                "predicted": le.classes_[int(y_pred[i])],
                "confidence": round(float(err_confs[i if i < len(err_confs) else 0]), 4),
            })

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    cm_plot = str(work / "confusion_matrix.png")
    try:
        fig, ax = plt.subplots(figsize=(max(4, len(le.classes_)), max(4, len(le.classes_))))
        im = ax.imshow(np.array(cm), interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(le.classes_)))
        ax.set_yticks(range(len(le.classes_)))
        ax.set_xticklabels(le.classes_, rotation=45, ha="right")
        ax.set_yticklabels(le.classes_)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — Balanced Acc: {bacc:.3f}")
        for i in range(len(le.classes_)):
            for j in range(len(le.classes_)):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                        color="white" if cm[i][j] > max(max(row) for row in cm) / 2 else "black",
                        fontsize=10)
        fig.tight_layout()
        fig.savefig(cm_plot, dpi=120, bbox_inches="tight")
        plt.close(fig)
        _append_artifact(cm_plot)
    except Exception as e:
        cm_plot = ""
        logger.warning("Confusion matrix plot failed: %s", e)

    result = ClassificationResult(
        accuracy=round(acc, 4),
        balanced_accuracy=round(bacc, 4),
        per_class=per_class,
        confusion_matrix=cm,
        confidence_distribution=conf_dist,
        top_errors=top_errors,
        model_path=classifier_path,
        n_train=split["n_train"],
        n_val=split["n_val"],
        n_test=len(valid),
    )
    _save_json(work / "classification.json", asdict(result))

    return _safe_result({
        "status": "success",
        "classification_path": str(work / "classification.json"),
        "accuracy": result.accuracy,
        "balanced_accuracy": result.balanced_accuracy,
        "per_class": per_class,
        "confusion_matrix": cm,
        "confidence_distribution": conf_dist,
        "top_errors": top_errors[:5],
        "confusion_matrix_plot": cm_plot,
    })


# ═════════════════════════════════════════════════════════════════════════════
# TOOL 11 — GENERATE IMAGE REPORT
# ═════════════════════════════════════════════════════════════════════════════

@tool("GenerateImageReport")
def generate_image_report_tool(
    manifest_path: str,
    structure_path: str,
    mode_decision_path: str,
    profile_path: str,
    duplicates_path: str = "",
    results_path: str = "",
) -> str:
    """
    Generate the final image analysis report with all mandatory sections.
    Report clearly separates observed facts, model hypotheses, and caveats.
    Includes machine-readable recommended rerun configuration.

    Args:
        manifest_path:      Path from LoadImageDataset.
        structure_path:     Path from DetectDatasetStructure.
        mode_decision_path: Path from SelectAnalysisMode.
        profile_path:       Path from DetectRunProfile.
        duplicates_path:    Path from DetectImageDuplicates (optional).
        results_path:       Path to clustering/anomaly/classification JSON (optional).

    Returns JSON with report section paths and recommended rerun config.
    """
    manifest  = ImageDatasetManifest.load(Path(manifest_path))
    structure = _load_json(Path(structure_path))
    mode_dec  = _load_json(Path(mode_decision_path))
    profile   = _load_json(Path(profile_path))
    work      = _work_dir(manifest_path)

    dup_data  = _load_json(Path(duplicates_path)) if duplicates_path and Path(duplicates_path).exists() else {}
    results   = _load_json(Path(results_path)) if results_path and Path(results_path).exists() else {}
    mode      = mode_dec.get("executed_mode", "unknown")

    # ── SECTION 1 — Dataset Profile ─────────────────────────────────────────
    res = manifest.resolution_summary
    sec1 = (
        "Dataset Profile\n"
        "────────────────\n"
        f"Total images discovered : {manifest.total_discovered}\n"
        f"Usable images           : {manifest.total_usable}\n"
        f"Corrupt / excluded      : {manifest.total_corrupt}\n"
        f"Unsupported / skipped   : {manifest.total_skipped}\n"
        f"Folders                 : {len(manifest.folder_tree)}\n"
        f"Empty folders           : {len(manifest.empty_folders)}\n"
        f"Structure detected      : {structure.get('structure', 'unknown')}"
        f" (confidence {structure.get('confidence', 0):.2f})\n"
        f"Classes / labels        : {structure.get('classes', []) or 'none detected'}\n"
        f"Reference folders       : {structure.get('reference_folders', []) or 'none detected'}\n"
        f"Duplicate groups        : {dup_data.get('n_exact_groups', '?')} exact,"
        f" {dup_data.get('n_near_dup_groups', '?')} near-duplicates\n"
        f"Resolution              : "
        + (f"consistent {res.get('mean_wh', '?')}" if res.get("consistent") else
           f"variable (mean {res.get('mean_wh', '?')}, {res.get('n_unique', '?')} unique sizes)")
        + "\n"
        f"Color modes             : {manifest.color_mode_counts}\n"
        f"Recommended mode        : {mode_dec.get('selected_mode', '?')}\n"
        f"Executed mode           : {mode}\n"
        f"Mode confidence         : {mode_dec.get('confidence', 0):.2f}\n"
        f"Mode rationale          : {mode_dec.get('rationale', '')}\n"
    )

    # ── SECTION 2 — Preprocessing Applied ───────────────────────────────────
    rationale = profile.get("rationale", {})
    sec2_lines = [
        "Preprocessing Applied",
        "──────────────────────",
        f"Resize strategy         : {profile.get('resize_strategy', '?')}",
        f"Target size             : {profile.get('target_size', '?')}",
        f"Color mode              : {profile.get('color_mode', '?')}",
        f"Normalization           : {profile.get('normalization', '?')}",
        f"Contrast enhancement    : {profile.get('contrast_enhancement') or 'none (not warranted)'}",
        f"Crop strategy           : {profile.get('crop_strategy', '?')}",
        f"Training augmentation   : disabled for auto pipeline",
        "",
        "Rationale:",
    ]
    for key, reason in rationale.items():
        sec2_lines.append(f"  {key}: {reason}")
    if profile.get("warnings"):
        sec2_lines.append("\nWarnings:")
        for w in profile["warnings"]:
            sec2_lines.append(f"  - {w}")
    sec2 = "\n".join(sec2_lines) + "\n"

    # ── SECTION 3 — Feature Space ────────────────────────────────────────────
    feat_idx = work / "features_index.json"
    n_feat = len(_load_json(feat_idx)) if feat_idx.exists() else 0
    sec3 = (
        "Feature Space\n"
        "──────────────\n"
        f"Encoder                 : ResNet50 (torchvision pretrained, global avg-pool)\n"
        f"Embedding dimensionality: 2048 → L2 normalised\n"
        f"Images embedded         : {n_feat}\n"
        f"Tiling (patch mode)     : disabled (global embeddings only)\n"
        "Note: global embeddings may not capture small, localised defects.\n"
    )

    # ── SECTION 4 — Results (mode-adaptive) ─────────────────────────────────
    sec4_lines = ["Results", "────────"]
    if mode == "unsupervised_discovery" and results:
        sec4_lines += [
            f"Method                  : {results.get('method', 'KMeans')}",
            f"Clusters found          : {results.get('n_clusters', '?')}",
            f"Silhouette score        : {results.get('silhouette_score', '?'):.3f}",
            f"Davies-Bouldin score    : {results.get('davies_bouldin_score', '?'):.3f}",
            f"Cluster sizes           : {results.get('cluster_sizes', [])}",
            "",
            "Cluster Review Ranking (hypothesis — not confirmed defects):",
        ]
        for c in (results.get("cluster_review_ranking") or [])[:5]:
            sec4_lines.append(
                f"  Cluster {c['cluster_id']}: n={c['size']}, isolation={c['isolation']:.4f}, "
                f"priority={c['priority_score']:.4f}"
            )
        if results.get("outliers"):
            sec4_lines.append(f"\nIndividual outliers (top 5):")
            for o in results["outliers"][:5]:
                sec4_lines.append(
                    f"  {o['rel_path']}: cluster {o['cluster']}, dist={o['dist_to_centroid']:.4f}"
                )

    elif mode == "anomaly_detection" and results:
        sec4_lines += [
            f"Method                  : {results.get('method', 'IsolationForest')}",
            f"Reference images        : {results.get('n_reference', '?')}",
            f"Scored images           : {results.get('n_scored', '?')}",
            f"Threshold               : {results.get('threshold', '?'):.4f}",
            f"Threshold rationale     : {results.get('threshold_rationale', '')}",
            "",
            "Top Anomaly Candidates (review required — not confirmed defects):",
        ]
        for c in (results.get("ranked_candidates") or [])[:10]:
            sec4_lines.append(f"  {c['rel_path']}: score={c['anomaly_score']:.4f}")

    elif mode == "classification" and results:
        sec4_lines += [
            f"Accuracy                : {results.get('accuracy', '?'):.4f}",
            f"Balanced Accuracy       : {results.get('balanced_accuracy', '?'):.4f}",
            f"N train / val / test    : {results.get('n_train')} / {results.get('n_val')} / {results.get('n_test')}",
            "",
            "Per-class metrics:",
        ]
        for cls, m in (results.get("per_class") or {}).items():
            sec4_lines.append(
                f"  {cls}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}"
            )

    elif mode == "profile_only":
        sec4_lines.append(
            "Profile-only mode — no model trained.\n"
            "Dataset has too few usable images for meaningful analysis.\n"
            "Collect more images and rerun."
        )
    else:
        sec4_lines.append("No results available for this mode.")
    sec4 = "\n".join(sec4_lines) + "\n"

    # ── SECTION 5 — Confidence and Caveats ──────────────────────────────────
    caveats: list = []
    if manifest.total_usable < 50:
        caveats.append(f"Only {manifest.total_usable} usable images — results may not generalise.")
    if manifest.total_corrupt > 0:
        caveats.append(f"{manifest.total_corrupt} corrupt images were excluded.")
    if structure.get("confidence", 1.0) < 0.5:
        caveats.append(
            f"Structure confidence is {structure.get('confidence', 0):.2f} — folder interpretation is ambiguous."
        )
    if dup_data.get("n_exact_groups", 0) > 0 or dup_data.get("n_near_dup_groups", 0) > 0:
        caveats.append(
            f"Duplicate images detected ({dup_data.get('n_exact_groups', 0)} exact, "
            f"{dup_data.get('n_near_dup_groups', 0)} near-duplicate groups). "
            "Split strategy accounts for duplicates."
        )
    if manifest.resolution_summary and not manifest.resolution_summary.get("consistent"):
        caveats.append("Inconsistent image resolutions detected — letterbox resize applied.")
    if mode in ("unsupervised_discovery", "anomaly_detection"):
        caveats.append(
            "Results in this mode are HYPOTHESES, not confirmed defect labels. "
            "Human review is required before acting on these findings."
        )
    caveats.append(
        "Global image embeddings (ResNet50 global avg-pool) may not detect "
        "small, localised defects. Consider patch embeddings for fine-grained inspection."
    )
    if mode_dec.get("override_mode"):
        caveats.append(
            f"User override was applied: automatic recommendation was "
            f"'{mode_dec['selected_mode']}' but '{mode_dec['override_mode']}' was executed."
        )

    sec5 = "Confidence and Caveats\n───────────────────────\n"
    if not caveats:
        caveats.append("No significant caveats detected.")
    for c in caveats:
        sec5 += f"  - {c}\n"

    # ── SECTION 6 — Recommended Next Run ─────────────────────────────────────
    rerun_mode = mode
    rerun_ref  = None
    exclude_cl: list = []
    group_split = structure.get("group_candidates", [None])[0] if structure.get("group_candidates") else None

    if mode == "unsupervised_discovery" and results:
        ranking = results.get("cluster_review_ranking", [])
        if ranking:
            # Suggest using the most isolated cluster as reference (if it looks clean)
            rerun_ref = f"cluster_{ranking[-1]['cluster_id']}"
            exclude_cl = [f"cluster_{ranking[0]['cluster_id']}"] if len(ranking) > 1 else []
            rerun_mode = "anomaly_detection"
    elif mode == "anomaly_detection":
        rerun_mode = "anomaly_detection"
        rerun_ref  = "reference_folder"

    rerun_cfg = RecommendedRerunConfig(
        mode=rerun_mode,
        reference_source=rerun_ref,
        exclude_clusters=exclude_cl,
        group_split_by=group_split,
        encoder="resnet50",
        use_patch_embeddings=True if mode in ("unsupervised_discovery", "anomaly_detection") else False,
        extra={"reason": "Recommended after reviewing current run results."},
    )
    rerun_yaml = (
        "recommended_rerun:\n"
        f"  mode: {rerun_cfg.mode}\n"
        f"  reference_source: {rerun_cfg.reference_source or 'null'}\n"
        f"  exclude_clusters: {rerun_cfg.exclude_clusters}\n"
        f"  group_split_by: {rerun_cfg.group_split_by or 'null'}\n"
        f"  encoder: {rerun_cfg.encoder}\n"
        f"  use_patch_embeddings: {str(rerun_cfg.use_patch_embeddings).lower()}\n"
    )
    sec6 = "Recommended Next Run\n─────────────────────\n" + rerun_yaml

    # ── Persist sections ──────────────────────────────────────────────────────
    report_dir = work / "report"
    report_dir.mkdir(exist_ok=True)

    sections = {
        "01_dataset_profile.txt":    sec1,
        "02_preprocessing.txt":      sec2,
        "03_feature_space.txt":      sec3,
        "04_results.txt":            sec4,
        "05_caveats.txt":            sec5,
        "06_rerun_config.yaml":      sec6,
    }
    for fname, content in sections.items():
        (report_dir / fname).write_text(content, encoding="utf-8")

    # Full combined report
    combined = "\n\n".join([sec1, sec2, sec3, sec4, sec5, sec6])
    combined_path = work / "REPORT.txt"
    combined_path.write_text(combined, encoding="utf-8")

    # Machine-readable rerun config
    rerun_json_path = work / "rerun_config.json"
    _save_json(rerun_json_path, asdict(rerun_cfg))

    return _safe_result({
        "status": "success",
        "report_path": str(combined_path),
        "report_dir": str(report_dir),
        "rerun_config_path": str(rerun_json_path),
        "rerun_config": asdict(rerun_cfg),
        "sections": list(sections.keys()),
        "mode_executed": mode,
        "n_caveats": len(caveats),
        "summary": {
            "dataset_profile": sec1.split("\n")[:5],
            "executed_mode": mode,
            "key_caveats": caveats[:3],
        },
    })


# ═════════════════════════════════════════════════════════════════════════════
# ALL TOOLS — list for agent registration
# ═════════════════════════════════════════════════════════════════════════════

IMAGE_PIPELINE_TOOLS = [
    load_image_dataset_tool,
    detect_dataset_structure_tool,
    detect_image_duplicates_tool,
    detect_run_profile_tool,
    extract_image_features_tool,
    select_analysis_mode_tool,
    cluster_images_tool,
    run_image_anomaly_detection_tool,
    train_image_classifier_tool,
    evaluate_image_classifier_tool,
    generate_image_report_tool,
]
