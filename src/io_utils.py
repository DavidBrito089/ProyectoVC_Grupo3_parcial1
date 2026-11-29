"""
io_utils.py
-----------
Carga del dataset y extracción de metadatos de cada archivo (dimensiones, canales,
formato, peso en disco y profundidad de bit).

Nota importante: OpenCV lee las imágenes en orden de canales **BGR**. Todas las
funciones de este proyecto trabajan internamente en **RGB**, por eso `read_rgb`
convierte explícitamente BGR -> RGB.
"""
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# Bits por canal según el "mode" de Pillow
_BITS_PER_CHANNEL = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "CMYK": 8,
                     "YCbCr": 8, "I;16": 16, "I": 32, "F": 32}


def list_dataset(root: str) -> pd.DataFrame:
    """Recorre root/<clase>/<imagen> y devuelve un DataFrame con (clase, archivo, ruta)."""
    rows = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith(VALID_EXT):
                rows.append({"clase": cls, "archivo": f, "ruta": os.path.join(cdir, f)})
    return pd.DataFrame(rows)


def read_rgb(path: str) -> np.ndarray:
    """Lee una imagen con OpenCV y la devuelve en RGB (uint8, HxWx3)."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"No se pudo leer {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def file_metadata(path: str) -> dict:
    """Lee formato, modo y dimensiones con Pillow; estima la profundidad multiplicando los bits por canal por el número de bandas y obtiene el peso del archivo."""
    with Image.open(path) as im:
        mode = im.mode
        fmt = im.format
        w, h = im.size
        n_channels = len(im.getbands())
    bits_ch = _BITS_PER_CHANNEL.get(mode, 8)
    return {
        "formato": fmt,
        "modo": mode,
        "ancho": w,
        "alto": h,
        "canales": n_channels,
        "bits_por_canal": bits_ch,
        "profundidad_bits": bits_ch * n_channels,  # p.ej. 8 bits x 3 canales = 24 bits
        "peso_kb": os.path.getsize(path) / 1024.0,
    }


def dataset_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Añade los metadatos de cada archivo al DataFrame del dataset."""
    meta = pd.DataFrame([file_metadata(p) for p in df["ruta"]])
    out = pd.concat([df.reset_index(drop=True), meta], axis=1)
    out["megapixeles"] = out["ancho"] * out["alto"] / 1e6
    return out
