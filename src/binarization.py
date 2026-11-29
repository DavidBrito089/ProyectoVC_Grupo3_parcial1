"""
binarization.py  (Challenge 4)
------------------------------
Umbralización/binarización de imágenes en escala de grises.

  * Umbral manual a partir del análisis del histograma (valle entre los dos modos
    principales del histograma suavizado).
  * Otsu: implementación propia (búsqueda exhaustiva del t que maximiza la varianza
    entre clases sigma_B^2) y la de OpenCV (cv2.THRESH_OTSU).
  * Técnicas adicionales para la comparación: Triángulo, Otsu con suavizado
    Gaussiano previo, CLAHE + Otsu y umbral adaptativo Gaussiano.

Como el dataset no tiene máscaras de segmentación (ground truth), se usan métricas
no supervisadas:
  * eta = sigma_B^2 / sigma_T^2  -> separabilidad de las dos clases (0..1).
  * Preservación de contornos: se compara el borde de la máscara binaria con los
    bordes estimados con Canny (referencia, no anotaciones reales) con una tolerancia de +-3 px
    (precisión: proporción del contorno próximo a la referencia; recall: proporción de la referencia próxima al contorno; F1: media armónica de ambas). La tolerancia admite pequeñas diferencias de posición.
  * Fragmentación: nº de "manchas" pequeñas (componentes conexas < 0.05% del área),
    que indican ruido / sobre-segmentación.
"""
import time

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Selección de umbral
# ----------------------------------------------------------------------------
def smooth_hist(hist: np.ndarray, k: int = 9) -> np.ndarray:
    """Suaviza el histograma con media móvil para eliminar picos espurios."""
    ker = np.ones(k) / k
    return np.convolve(hist.astype(np.float64), ker, mode="same")


def histogram_valley(hist: np.ndarray, min_dist: int = 40, k: int = 9) -> int:
    """Umbral 'de valle': localiza los dos picos dominantes del histograma suavizado
    (separados al menos min_dist niveles) y devuelve el mínimo entre ellos."""
    h = smooth_hist(hist, k)
    p1 = int(np.argmax(h))
    cand = h.copy()
    cand[max(0, p1 - min_dist):min(256, p1 + min_dist)] = -1   # excluye la vecindad del 1er pico
    p2 = int(np.argmax(cand))
    lo, hi = sorted((p1, p2))
    return int(lo + np.argmin(h[lo:hi + 1]))


def otsu_threshold_own(gray: np.ndarray):
    """Otsu divide los niveles en dos clases para cada umbral y escoge el que maximiza su varianza entre clases. Devuelve el umbral, la curva de varianza y eta, la proporción respecto a la varianza total."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()                       # p_i = f_i / N
    i = np.arange(256)
    w1 = np.cumsum(p)                           # omega_1(t)
    mu = np.cumsum(i * p)                       # momento acumulado de 1er orden
    mu_t = mu[-1]                               # media total
    w2 = 1.0 - w1                               # omega_2(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        # sigma_B^2 = w1 (mu1 - muT)^2 + w2 (mu2 - muT)^2 = (muT*w1 - mu)^2 / (w1*w2)
        sb2 = (mu_t * w1 - mu) ** 2 / (w1 * w2)
    sb2 = np.nan_to_num(sb2)
    t = int(np.argmax(sb2))
    var_t = float((((i - mu_t) ** 2) * p).sum())
    eta = float(sb2[t] / var_t) if var_t > 0 else 0.0
    return t, sb2, eta


def separability(gray: np.ndarray, t: int) -> float:
    """eta(t) = sigma_B^2(t) / sigma_T^2 para un umbral arbitrario t."""
    _, sb2, _ = otsu_threshold_own(gray)
    var_t = gray.astype(np.float64).var()
    return float(sb2[int(np.clip(t, 0, 255))] / var_t) if var_t > 0 else 0.0


# ----------------------------------------------------------------------------
# Métodos de binarización (todos devuelven (umbral, máscara uint8 0/255))
# ----------------------------------------------------------------------------
def binarize_manual(gray, t):
    t_, m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
    return t_, m


def binarize_otsu(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def binarize_triangle(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)


def binarize_blur_otsu(gray, k=5):
    g = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def binarize_clahe_otsu(gray, clip=2.0, tiles=8):
    g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def binarize_adaptive(gray, block_frac=0.08, c=5):
    """Umbral local = media gaussiana de una ventana (≈8% del lado menor) menos C."""
    b = int(min(gray.shape) * block_frac) | 1     # tamaño impar
    b = max(b, 11)
    m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, c)
    return np.nan, m


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def reference_edges(gray: np.ndarray) -> np.ndarray:
    """Bordes de referencia estimados: Canny sobre la imagen suavizada, con umbrales
    calculados a partir de la mediana (regla habitual 0.66*med, 1.33*med)."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(g))
    lo, hi = int(max(10, 0.66 * med)), int(min(255, max(30, 1.33 * med)))
    return cv2.Canny(g, lo, hi) > 0


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Contorno de la máscara binaria = gradiente morfológico (dilatación - erosión)."""
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, _K3) > 0


def contour_metrics(mask: np.ndarray, edges: np.ndarray, tol: int = 3) -> dict:
    bnd = mask_boundary(mask)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    e_dil = cv2.dilate(edges.astype(np.uint8), ker) > 0
    b_dil = cv2.dilate(bnd.astype(np.uint8), ker) > 0
    n_b, n_e = bnd.sum(), edges.sum()
    prec = float((bnd & e_dil).sum() / n_b) if n_b else 0.0   # contorno que cae sobre bordes reales
    rec = float((edges & b_dil).sum() / n_e) if n_e else 0.0  # bordes reales recuperados
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision_borde": prec, "recall_borde": rec, "F1_borde": f1}


def fragmentation(mask: np.ndarray, min_frac: float = 5e-4) -> int:
    """Nº de componentes conexas pequeñas (blancas y negras) -> ruido de la binarización."""
    area_min = mask.size * min_frac
    total = 0
    for m in (mask, 255 - mask):
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        total += int((stats[1:, cv2.CC_STAT_AREA] < area_min).sum())
    return total


def evaluate_mask(gray, mask, t, edges) -> dict:
    out = contour_metrics(mask, edges)
    out["umbral"] = float(t) if t is not None else np.nan
    out["frac_blanco"] = float((mask > 0).mean())
    out["manchas_ruido"] = fragmentation(mask)
    # separabilidad: solo definida para umbrales globales
    out["eta"] = separability(gray, int(t)) if t is not None and not np.isnan(t) else np.nan
    return out


def timed(fn, *args):
    t0 = time.perf_counter()
    r = fn(*args)
    return r, (time.perf_counter() - t0) * 1000
