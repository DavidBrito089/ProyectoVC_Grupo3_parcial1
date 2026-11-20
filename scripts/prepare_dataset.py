"""
prepare_dataset.py
------------------
Descarga el "Multi-class Weather Dataset" (Kaggle: pratik2901/multiclass-weather-dataset)
y construye el subconjunto usado en el proyecto: N imágenes por clase (por defecto 70),
seleccionadas aleatoriamente con semilla fija para que el experimento sea reproducible.

Uso:
    python scripts/prepare_dataset.py                 # descarga desde Kaggle y arma el subconjunto
    python scripts/prepare_dataset.py --zip ruta.zip  # usa un zip ya descargado
    python scripts/prepare_dataset.py --per-class 60 --seed 7

Resultado:
    data/weather_subset/<Clase>/<archivo>.jpg
    data/weather_subset/manifest.csv   (clase, archivo, ruta original)
"""
import argparse
import csv
import os
import random
import shutil
import sys
import tempfile
import zipfile

import cv2
import requests

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/pratik2901/multiclass-weather-dataset"
CLASSES = ["Cloudy", "Rain", "Shine", "Sunrise"]
VALID_EXT = (".jpg", ".jpeg", ".png")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "weather_subset")


def download_zip(dest_dir: str) -> str:
    """Descarga el zip público del dataset desde la API de Kaggle."""
    path = os.path.join(dest_dir, "weather.zip")
    print(f"Descargando dataset desde {KAGGLE_URL} ...")
    # Se usa requests porque urllib altera la URL firmada a la que redirige Kaggle (da 404)
    with requests.get(KAGGLE_URL, stream=True, timeout=60) as r, open(path, "wb") as f:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    return path


def is_valid_rgb(path: str) -> bool:
    """Solo se aceptan imágenes que OpenCV pueda leer y que tengan 3 canales (RGB)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return img is not None and img.ndim == 3 and img.shape[2] == 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="zip ya descargado del dataset")
    ap.add_argument("--per-class", type=int, default=70)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="weather_")
    zip_path = args.zip or download_zip(tmp)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)

    # El zip contiene "Multi-class Weather Dataset/<Clase>/..."
    base = None
    for dirpath, dirnames, _ in os.walk(tmp):
        if all(c in dirnames for c in CLASSES):
            base = dirpath
            break
    if base is None:
        sys.exit("No se encontró la estructura de carpetas esperada en el zip.")

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    rng = random.Random(args.seed)
    rows = []
    for cls in CLASSES:
        src = os.path.join(base, cls)
        files = sorted(f for f in os.listdir(src) if f.lower().endswith(VALID_EXT))
        files = [f for f in files if is_valid_rgb(os.path.join(src, f))]
        chosen = sorted(rng.sample(files, args.per_class))
        os.makedirs(os.path.join(OUT_DIR, cls), exist_ok=True)
        for f in chosen:
            shutil.copy2(os.path.join(src, f), os.path.join(OUT_DIR, cls, f))
            rows.append({"clase": cls, "archivo": f, "total_clase_original": len(files)})
        print(f"{cls:8s}: {len(files)} imágenes válidas -> {len(chosen)} seleccionadas")

    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Subconjunto guardado en {OUT_DIR} ({len(rows)} imágenes)")


if __name__ == "__main__":
    main()
