"""
tests/test_pipeline_detection.py
Unit tests for detect_pipeline() and get_detection_diagnostics().

No LLM, no network, no Ollama — pure schema / file-structure tests.
All synthetic fixtures are created in pytest tmp_path.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image as PILImage

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agents_logic import detect_pipeline, get_detection_diagnostics

pytestmark = pytest.mark.smoke


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_zip(tmp_path: Path, entries: dict[str, bytes], name="test.zip") -> str:
    """Create a ZIP file from {member_name: bytes} dict. Returns path string."""
    zip_path = tmp_path / name
    with zipfile.ZipFile(zip_path, "w") as zf:
        for member, data in entries.items():
            zf.writestr(member, data)
    return str(zip_path)


def _fake_jpeg_bytes() -> bytes:
    """Minimal valid JPEG header bytes (enough for zipfile name-based routing)."""
    buf = io.BytesIO()
    PILImage.new("RGB", (16, 16), (100, 100, 100)).save(buf, format="JPEG")
    return buf.getvalue()


def _fake_png_bytes() -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (16, 16), (200, 50, 50)).save(buf, format="PNG")
    return buf.getvalue()


def _wide_spectral_csv(n_wavelengths: int = 350, n_rows: int = 5,
                        extra_cols: list[str] | None = None) -> str:
    """Return CSV text with numeric wavelength column names (wide spectral format)."""
    wavelengths = [str(1100 + i * 4) for i in range(n_wavelengths)]
    cols = ["sample_id"] + (extra_cols or []) + wavelengths
    lines = [",".join(cols)]
    rng = np.random.default_rng(0)
    for i in range(n_rows):
        values = [f"s{i}"] + ([str(i)] if extra_cols else []) + [f"{v:.4f}" for v in rng.random(n_wavelengths)]
        lines.append(",".join(values))
    return "\n".join(lines)


def _timestamp_csv(n_rows: int = 10) -> str:
    """Return CSV text with an ISO-8601 date column and sensor columns."""
    lines = ["date,sensor_1,sensor_2,sensor_3"]
    for i in range(n_rows):
        lines.append(f"2024-01-{i+1:02d},{1.0+i*0.1:.2f},{2.0+i*0.2:.2f},{0.5+i*0.05:.3f}")
    return "\n".join(lines)


def _detect(tmp_path, csv_text: str | None = None, filename: str = "data.csv",
            task: str = "predict outcome", group_id_col: str = "",
            ts_task_mode: str = "", target_col: str = "label",
            override: str = "") -> str:
    if csv_text is not None:
        p = tmp_path / filename
        p.write_text(csv_text, encoding="utf-8")
        return detect_pipeline(str(p), task, group_id_col, ts_task_mode, override, target_col)
    return detect_pipeline("", task, group_id_col, ts_task_mode, override, target_col)


# ═════════════════════════════════════════════════════════════════════════════
# 1. Explicit override — highest priority
# ═════════════════════════════════════════════════════════════════════════════

class TestExplicitOverride:

    def test_override_respected_for_tabular(self, tmp_path):
        # Even with an image directory, override wins
        (tmp_path / "img.jpg").write_bytes(_fake_jpeg_bytes())
        result = detect_pipeline(str(tmp_path), "inspect", pipeline_override="tabular")
        assert result == "tabular"

    def test_override_respected_for_spectral(self, tmp_path):
        p = tmp_path / "business.csv"
        p.write_text("customer,age,income,purchase\n1,25,50000,yes\n")
        result = detect_pipeline(str(p), "predict purchase",
                                 pipeline_override="spectral", target_col="purchase")
        assert result == "spectral"

    def test_invalid_override_is_ignored(self, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("a,b,c\n1,2,3\n")
        result = detect_pipeline(str(p), "predict c",
                                 pipeline_override="invalid_pipeline", target_col="c")
        assert result in ("tabular", "spectral", "timeseries_forecast", "timeseries_classify")


# ═════════════════════════════════════════════════════════════════════════════
# 2. ZIP containing only images → image_auto
# ═════════════════════════════════════════════════════════════════════════════

class TestZipImageRouting:

    def test_zip_only_images_routes_image_auto(self, tmp_path):
        entries = {f"img_{i}.jpg": _fake_jpeg_bytes() for i in range(10)}
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "analyze parts")
        assert result == "image_auto"

    def test_zip_images_no_task_keywords_still_image_auto(self, tmp_path):
        """Bug fix: previously required image keywords in task description."""
        entries = {f"part_{i}.png": _fake_png_bytes() for i in range(8)}
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "classify sensor readings")
        # Must NOT fall through to tabular just because task lacks image words
        assert result == "image_auto"

    def test_zip_images_with_metadata_csv_routes_image_auto(self, tmp_path):
        """Images dominant: a single labels.csv should not flip routing to tabular."""
        entries = {f"img_{i}.jpg": _fake_jpeg_bytes() for i in range(8)}
        entries["labels.csv"] = b"filename,label\nimg_0.jpg,good\n"
        entries["README.txt"] = b"Dataset description."
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "classify parts")
        assert result == "image_auto"

    def test_zip_data_dominant_does_not_route_image_auto(self, tmp_path):
        """One image + many CSV files → not image_auto."""
        entries = {"img_0.jpg": _fake_jpeg_bytes()}
        entries.update({f"data_{i}.csv": b"a,b\n1,2\n" for i in range(9)})
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "predict values", target_col="b")
        assert result != "image_auto"

    def test_corrupt_zip_returns_unknown(self, tmp_path):
        zip_path = tmp_path / "bad.zip"
        zip_path.write_bytes(b"not a zip file")
        result = detect_pipeline(str(zip_path), "analyze")
        assert result == "unknown"

    def test_corrupt_zip_diagnostics_contain_error(self, tmp_path):
        zip_path = tmp_path / "bad.zip"
        zip_path.write_bytes(b"\x50\x4b\x00\x00 garbage")
        detect_pipeline(str(zip_path), "analyze")
        diag = get_detection_diagnostics()
        assert "error" in diag.get("zip_contents", {})

    def test_zip_three_images_meets_threshold(self, tmp_path):
        """Exactly the minimum image count (3) must qualify."""
        entries = {f"img_{i}.jpg": _fake_jpeg_bytes() for i in range(3)}
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "detect defects")
        assert result == "image_auto"

    def test_zip_two_images_does_not_meet_threshold(self, tmp_path):
        """Below minimum image count → not image_auto."""
        entries = {f"img_{i}.jpg": _fake_jpeg_bytes() for i in range(2)}
        entries["data.csv"] = b"a,b\n1,2\n"
        zip_path = _make_zip(tmp_path, entries)
        result = detect_pipeline(zip_path, "detect defects")
        assert result != "image_auto"


# ═════════════════════════════════════════════════════════════════════════════
# 3. Flat image directory → image_auto
# ═════════════════════════════════════════════════════════════════════════════

class TestDirectoryRouting:

    def test_flat_image_dir_routes_image_auto(self, tmp_path):
        for i in range(5):
            PILImage.new("RGB", (16, 16)).save(str(tmp_path / f"img_{i}.jpg"))
        result = detect_pipeline(str(tmp_path), "inspect parts")
        assert result == "image_auto"

    def test_empty_dir_routes_image_auto(self, tmp_path):
        result = detect_pipeline(str(tmp_path), "some task")
        assert result == "image_auto"

    def test_directory_overrides_any_task_keywords(self, tmp_path):
        result = detect_pipeline(str(tmp_path), "predict revenue with FTIR data")
        assert result == "image_auto"


# ═════════════════════════════════════════════════════════════════════════════
# 4. CSV time-series detection — schema-based (no task keywords required)
# ═════════════════════════════════════════════════════════════════════════════

class TestTimeSeriesDetection:

    def test_timestamp_csv_routes_timeseries(self, tmp_path):
        """Bug fix: ISO-8601 date column detected without TS keywords in task."""
        p = tmp_path / "ts.csv"
        p.write_text(_timestamp_csv(), encoding="utf-8")
        result = detect_pipeline(str(p), "predict machine degradation",
                                 target_col="sensor_1")
        assert result in ("timeseries_forecast", "timeseries_classify")

    def test_timestamp_csv_diagnostics_flag_schema(self, tmp_path):
        p = tmp_path / "ts.csv"
        p.write_text(_timestamp_csv(), encoding="utf-8")
        detect_pipeline(str(p), "predict output", target_col="sensor_1")
        diag = get_detection_diagnostics()
        assert diag["schema_signals"].get("timeseries_schema") is True

    def test_group_id_col_routes_timeseries(self, tmp_path):
        p = tmp_path / "panel.csv"
        p.write_text("cycle_id,t,value,label\n1,0,1.2,good\n1,1,1.3,good\n")
        result = detect_pipeline(str(p), "classify cycles",
                                 group_id_col="cycle_id", target_col="label")
        assert result in ("timeseries_forecast", "timeseries_classify")

    def test_ts_task_mode_forecast_respected(self, tmp_path):
        p = tmp_path / "panel.csv"
        p.write_text("cycle_id,t,value\n1,0,1.2\n1,1,1.3\n")
        result = detect_pipeline(str(p), "forecast",
                                 group_id_col="cycle_id", ts_task_mode="forecast")
        assert result == "timeseries_forecast"

    def test_numeric_time_column_name_triggers_ts(self, tmp_path):
        """Column named 'timestamp' (numeric) should trigger TS detection."""
        p = tmp_path / "numeric_ts.csv"
        lines = ["timestamp,v1,v2,target"]
        for i in range(20):
            lines.append(f"{i},{1+i*0.1:.2f},{2+i*0.2:.2f},{i%2}")
        p.write_text("\n".join(lines))
        result = detect_pipeline(str(p), "predict output", target_col="target")
        assert result in ("timeseries_forecast", "timeseries_classify")

    def test_ordinary_business_csv_does_not_route_timeseries(self, tmp_path):
        p = tmp_path / "business.csv"
        p.write_text("customer_id,age,income,purchase\n1,25,50000,yes\n2,30,60000,no\n")
        result = detect_pipeline(str(p), "predict purchase", target_col="purchase")
        assert result == "tabular"


# ═════════════════════════════════════════════════════════════════════════════
# 5. Spectral schema detection — schema-based (no task keywords required)
# ═════════════════════════════════════════════════════════════════════════════

class TestSpectralDetection:

    def test_wide_numeric_columns_routes_spectral(self, tmp_path):
        """Bug fix: 350 wavelength columns detected without FTIR/NIR keywords."""
        p = tmp_path / "wide_spectral.csv"
        p.write_text(_wide_spectral_csv(n_wavelengths=350))
        result = detect_pipeline(str(p), "classify material type", target_col="label")
        assert result == "spectral"

    def test_wide_spectral_diagnostics_flag_schema(self, tmp_path):
        p = tmp_path / "wide.csv"
        p.write_text(_wide_spectral_csv(n_wavelengths=30))
        detect_pipeline(str(p), "classify")
        diag = get_detection_diagnostics()
        assert diag["schema_signals"].get("spectral_schema") is True

    def test_long_format_wavelength_column_routes_spectral(self, tmp_path):
        """Long-format: 'wavelength' column name is a spectral axis indicator."""
        rows = ["sample_id,wavelength,absorbance,label"]
        for s in range(5):
            for w in range(40):
                rows.append(f"s{s},{1100+w*4},{np.random.rand():.4f},good")
        p = tmp_path / "long_spectral.csv"
        p.write_text("\n".join(rows))
        result = detect_pipeline(str(p), "classify material", target_col="label")
        assert result == "spectral"

    def test_long_format_wavenumber_column_routes_spectral(self, tmp_path):
        rows = ["id,wavenumber,transmittance"]
        for i in range(20):
            rows.append(f"{i},{400+i*10},{np.random.rand():.4f}")
        p = tmp_path / "wavenumber.csv"
        p.write_text("\n".join(rows))
        result = detect_pipeline(str(p), "analyze spectrum")
        assert result == "spectral"

    def test_few_numeric_cols_does_not_trigger_spectral(self, tmp_path):
        """Only 5 numeric-named columns — below the threshold of 20."""
        cols = ["id"] + [str(i) for i in range(5)]
        rows = [",".join(cols), ",".join(["s0"] + ["1.0"] * 5)]
        p = tmp_path / "small.csv"
        p.write_text("\n".join(rows))
        result = detect_pipeline(str(p), "predict target", target_col="5")
        # Should not be spectral (only 4 non-target numeric cols)
        assert result != "spectral"

    def test_keyword_spectral_still_works_as_fallback(self, tmp_path):
        """Existing keyword-based path must still work for backward compatibility."""
        p = tmp_path / "s.csv"
        p.write_text("sample,feature1,feature2,label\ns1,1.2,3.4,A\n")
        result = detect_pipeline(str(p), "analyze FTIR data", target_col="label")
        assert result == "spectral"


# ═════════════════════════════════════════════════════════════════════════════
# 6. Ordinary tabular CSV → tabular
# ═════════════════════════════════════════════════════════════════════════════

class TestTabularDetection:

    def test_ordinary_business_csv_routes_tabular(self, tmp_path):
        p = tmp_path / "business.csv"
        p.write_text("customer_id,age,income,churn\n1,25,50000,yes\n2,30,60000,no\n")
        result = detect_pipeline(str(p), "predict churn", target_col="churn")
        assert result == "tabular"

    def test_no_signals_defaults_to_tabular(self, tmp_path):
        p = tmp_path / "generic.csv"
        p.write_text("a,b,c\n1,2,3\n4,5,6\n")
        result = detect_pipeline(str(p), "analyze data", target_col="c")
        assert result == "tabular"

    def test_tabular_routes_not_unknown(self, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("x,y\n1,2\n")
        result = detect_pipeline(str(p), "predict y", target_col="y")
        assert result != "unknown"


# ═════════════════════════════════════════════════════════════════════════════
# 7. Diagnostics structure
# ═════════════════════════════════════════════════════════════════════════════

class TestDiagnostics:

    def test_diagnostics_always_populated(self, tmp_path):
        p = tmp_path / "d.csv"
        p.write_text("a,b\n1,2\n")
        detect_pipeline(str(p), "predict b", target_col="b")
        diag = get_detection_diagnostics()
        assert "received_path" in diag
        assert "selected_pipeline" in diag
        assert "rationale" in diag
        assert diag["selected_pipeline"] is not None

    def test_diagnostics_include_schema_signals(self, tmp_path):
        p = tmp_path / "ts.csv"
        p.write_text(_timestamp_csv())
        detect_pipeline(str(p), "predict sensor", target_col="sensor_1")
        diag = get_detection_diagnostics()
        assert "schema_signals" in diag

    def test_diagnostics_include_zip_contents(self, tmp_path):
        entries = {f"img_{i}.jpg": _fake_jpeg_bytes() for i in range(5)}
        zip_path = _make_zip(tmp_path, entries)
        detect_pipeline(zip_path, "classify")
        diag = get_detection_diagnostics()
        assert "zip_contents" in diag
        assert diag["zip_contents"]["image_count"] == 5

    def test_diagnostics_rationale_is_string(self, tmp_path):
        p = tmp_path / "d.csv"
        p.write_text("a,b\n1,2\n")
        detect_pipeline(str(p), "predict b", target_col="b")
        diag = get_detection_diagnostics()
        assert isinstance(diag["rationale"], str)
        assert len(diag["rationale"]) > 0


# ═════════════════════════════════════════════════════════════════════════════
# 8. Unknown file type — explicit, not silent tabular
# ═════════════════════════════════════════════════════════════════════════════

class TestUnknownRouting:

    def test_unsupported_extension_returns_unknown(self, tmp_path):
        p = tmp_path / "data.hdf5"
        p.write_bytes(b"\x89HDF\r\n\x1a\n")
        result = detect_pipeline(str(p), "analyze")
        assert result == "unknown"

    def test_dat_extension_returns_unknown(self, tmp_path):
        p = tmp_path / "data.dat"
        p.write_bytes(b"some binary data")
        result = detect_pipeline(str(p), "analyze")
        assert result == "unknown"
