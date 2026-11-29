"""
equalization.py  (Challenge 3)
------------------------------
Ecualización global del histograma (implementación propia y cv2.equalizeHist) y
ecualización adaptativa CLAHE (Contrast Limited Adaptive Histogram Equalization).

Ecualización (diapositivas "Modificación del histograma"):
    H(i) = sum_{k<=i} h(k)                         (histograma acumulado, CDF)
    i'   = round( (H(i) - H_min) / (N*M - H_min) * L_max )
donde H_min es el acumulado del primer nivel presente; así el nivel más oscuro presente se lleva a 0 y el más claro a 255. La tabla LUT asigna a cada nivel su valor ecualizado; si la imagen es constante, se devuelve una copia para evitar dividir entre cero.
"""
import cv2
import numpy as np


def equalize_own(gray: np.ndarray) -> np.ndarray:
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist)                       # H(i)
    cdf_min = cdf[np.nonzero(hist)[0][0]]       # acumulado del primer nivel no vacío
    n = gray.size
    if n == cdf_min:                            # imagen constante: no hay nada que ecualizar
        return gray.copy()
    lut = (cdf - cdf_min) * 255.0 / (n - cdf_min)
    lut = np.clip(np.rint(lut), 0, 255).astype(np.uint8)
    return lut[gray]


def equalize_cv(gray: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(gray)


def clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """CLAHE: ecualiza por bloques (tiles x tiles), limitando el histograma local a `clip`
    veces el valor medio para no amplificar ruido, e interpola bilinealmente entre bloques."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def clahe_color(rgb: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """CLAHE aplicado solo al canal de luminancia L* del espacio CIELAB (conserva el color)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = clahe(lab[..., 0], clip, tiles)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def zone_detail(orig: np.ndarray, out: np.ndarray, low: int = 60, high: int = 195, k: int = 7) -> dict:
    """Mide el detalle local (desviación estándar en una ventana k x k) dentro de las
    zonas oscuras (orig < low) y claras (orig > high) de la imagen ORIGINAL, antes y
    después del procesamiento. Un cociente > 1 indica mayor variación local, que también puede incluir ruido."""
    def local_std(img):
        f = img.astype(np.float32)
        mu = cv2.blur(f, (k, k))
        mu2 = cv2.blur(f * f, (k, k))
        return np.sqrt(np.maximum(mu2 - mu * mu, 0))

    s_in, s_out = local_std(orig), local_std(out)
    res = {}
    for name, mask in (("oscura", orig < low), ("clara", orig > high)):
        frac = float(mask.mean())
        if mask.sum() < 50:     # zona prácticamente inexistente en esta imagen
            res[f"detalle_{name}_ratio"] = np.nan
        else:
            res[f"detalle_{name}_ratio"] = float(s_out[mask].mean() / max(s_in[mask].mean(), 1e-3))
        res[f"frac_{name}"] = frac
    return res
