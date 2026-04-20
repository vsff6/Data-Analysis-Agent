"""
Generate synthetic test datasets for all 4 pipeline types.
Run once to create CSV/ZIP files used by test_suite.py.

Usage:
    python tests/generate_datasets.py
"""

import os
import io
import sys
import zipfile
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)


# ─── 1. SPECTRAL (synthetic FTIR-like) ────────────────────────────────────────
def gen_spectral_binary():
    """150 samples × 400 wavenumbers. Binary label: 0=class_A, 1=class_B."""
    n, w = 150, 400
    wavenumbers = np.linspace(400, 4000, w)

    def _spectrum(label):
        base = np.exp(-((wavenumbers - 1700) ** 2) / (2 * 150**2))
        if label == 1:
            base += 0.6 * np.exp(-((wavenumbers - 2900) ** 2) / (2 * 100**2))
        return base + RNG.normal(0, 0.02, w)

    labels = RNG.integers(0, 2, n)
    X = np.array([_spectrum(l) for l in labels])

    cols = [f"Unnamed: {i}" for i in range(w)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "sample_id", [f"S{i:04d}" for i in range(n)])
    df["label"] = labels
    path = os.path.join(OUT, "spectral_binary.csv")
    df.to_csv(path, index=True)
    print(f"  [spectral_binary]  {df.shape}  -> {path}")
    return path


def gen_spectral_multiclass():
    """180 samples × 300 wavenumbers. 3-class label."""
    n, w = 180, 300
    wavenumbers = np.linspace(400, 3000, w)
    peaks = {0: 1000, 1: 1700, 2: 2900}

    def _spectrum(label):
        base = np.exp(-((wavenumbers - peaks[label]) ** 2) / (2 * 120**2))
        return base + RNG.normal(0, 0.015, w)

    labels = RNG.integers(0, 3, n)
    X = np.array([_spectrum(l) for l in labels])
    cols = [f"Unnamed: {i}" for i in range(w)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "sample_id", [f"S{i:04d}" for i in range(n)])
    df["species"] = labels
    path = os.path.join(OUT, "spectral_multiclass.csv")
    df.to_csv(path, index=True)
    print(f"  [spectral_multi]   {df.shape}  -> {path}")
    return path


# ─── 2. TABULAR ───────────────────────────────────────────────────────────────
def gen_tabular_binary():
    """Breast-cancer-style: 400 samples × 20 features, binary target."""
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=400, n_features=20, n_informative=10,
        n_redundant=4, random_state=42
    )
    cols = [f"feat_{i:02d}" for i in range(20)]
    df = pd.DataFrame(X, columns=cols)
    df["malignant"] = y
    path = os.path.join(OUT, "tabular_binary.csv")
    df.to_csv(path, index=False)
    print(f"  [tabular_binary]   {df.shape}  -> {path}")
    return path


def gen_tabular_multiclass():
    """Wine-style: 178 samples × 13 features, 3-class target."""
    from sklearn.datasets import load_wine
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["wine_class"] = wine.target
    path = os.path.join(OUT, "tabular_multiclass.csv")
    df.to_csv(path, index=False)
    print(f"  [tabular_multi]    {df.shape}  -> {path}")
    return path


def gen_tabular_regression():
    """California-housing-style: 500 samples × 8 features, continuous target."""
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=500, n_features=8, noise=20, random_state=42)
    cols = [f"x{i}" for i in range(8)]
    df = pd.DataFrame(X, columns=cols)
    df["price"] = y
    path = os.path.join(OUT, "tabular_regression.csv")
    df.to_csv(path, index=False)
    print(f"  [tabular_regress]  {df.shape}  -> {path}")
    return path


# ─── 3. TIME SERIES ───────────────────────────────────────────────────────────
def gen_timeseries_regression():
    """
    Univariate energy-consumption-style ts with trend + weekly seasonality + noise.
    Target: energy_kwh (regression).
    """
    n = 730  # 2 years daily
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    trend = np.linspace(100, 140, n)
    seasonal = 15 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = RNG.normal(0, 5, n)
    y = trend + seasonal + noise
    df = pd.DataFrame({
        "date": dates,
        "temp_c": 20 + 10 * np.sin(2 * np.pi * np.arange(n) / 365) + RNG.normal(0, 2, n),
        "humidity": 60 + 15 * np.cos(2 * np.pi * np.arange(n) / 365) + RNG.normal(0, 3, n),
        "is_weekend": (dates.dayofweek >= 5).astype(int),
        "energy_kwh": np.round(y, 3),
    })
    path = os.path.join(OUT, "timeseries_regression.csv")
    df.to_csv(path, index=False)
    print(f"  [ts_regression]    {df.shape}  -> {path}")
    return path


def gen_timeseries_classification():
    """
    Multi-sensor anomaly detection: 1000 timesteps, binary anomaly label.
    Anomalies are injected as sudden spikes in sensor readings.
    """
    n = 1000
    dates = pd.date_range("2023-01-01", periods=n, freq="H")
    s1 = np.sin(2 * np.pi * np.arange(n) / 24) + RNG.normal(0, 0.1, n)
    s2 = np.cos(2 * np.pi * np.arange(n) / 24) + RNG.normal(0, 0.1, n)
    s3 = 0.5 * s1 + 0.3 * s2 + RNG.normal(0, 0.05, n)
    anomaly = np.zeros(n, dtype=int)
    spike_idx = RNG.choice(n, 40, replace=False)
    s1[spike_idx] += RNG.uniform(3, 6, 40)
    anomaly[spike_idx] = 1
    df = pd.DataFrame({
        "timestamp": dates, "sensor_1": np.round(s1, 4),
        "sensor_2": np.round(s2, 4), "sensor_3": np.round(s3, 4),
        "anomaly": anomaly,
    })
    path = os.path.join(OUT, "timeseries_classification.csv")
    df.to_csv(path, index=False)
    print(f"  [ts_classification]{df.shape}  -> {path}")
    return path


# ─── 4. IMAGE ─────────────────────────────────────────────────────────────────
def gen_image_classification():
    """
    Synthetic colored shapes (circles / squares / triangles) in 32×32 RGB PNGs.
    3 classes, 90 images each = 270 total. Packed into images.zip.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  [image] PIL not installed — skipping. Run: pip install Pillow")
        return None

    zip_path = os.path.join(OUT, "images.zip")
    labels_rows = []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for cls_id, (cls_name, color, shape) in enumerate([
            ("circle",   (220, 60, 60),  "circle"),
            ("square",   (60, 100, 220), "square"),
            ("triangle", (60, 200, 80),  "triangle"),
        ]):
            for i in range(90):
                img = Image.new("RGB", (32, 32), (240, 240, 240))
                draw = ImageDraw.Draw(img)
                x0, y0 = RNG.integers(4, 14), RNG.integers(4, 14)
                x1, y1 = x0 + RNG.integers(8, 16), y0 + RNG.integers(8, 16)
                if shape == "circle":
                    draw.ellipse([x0, y0, x1, y1], fill=color)
                elif shape == "square":
                    draw.rectangle([x0, y0, x1, y1], fill=color)
                else:
                    draw.polygon([(x0, y1), (x1, y1), ((x0+x1)//2, y0)], fill=color)
                buf = io.BytesIO()
                img.save(buf, "PNG")
                fname = f"{cls_name}/{cls_name}_{i:03d}.png"
                zf.writestr(fname, buf.getvalue())
                labels_rows.append({"filename": fname, "label": cls_name, "class_id": cls_id})

    df_labels = pd.DataFrame(labels_rows)
    labels_path = os.path.join(OUT, "images_labels.csv")
    df_labels.to_csv(labels_path, index=False)
    print(f"  [image_cls]        {df_labels.shape}  -> {zip_path} + {labels_path}")
    return zip_path


if __name__ == "__main__":
    import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Generating synthetic test datasets...")
    print("\n--- Spectral ---")
    gen_spectral_binary()
    gen_spectral_multiclass()
    print("\n--- Tabular ---")
    gen_tabular_binary()
    gen_tabular_multiclass()
    gen_tabular_regression()
    print("\n--- Time Series ---")
    gen_timeseries_regression()
    gen_timeseries_classification()
    print("\n--- Images ---")
    gen_image_classification()
    print(f"\nAll datasets written to: {OUT}")
