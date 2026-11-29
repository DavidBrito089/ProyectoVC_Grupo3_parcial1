"""
contrast.py  (Challenge 2)
--------------------------
Transformaciones puntuales de contraste implementadas desde cero mediante tablas de
consulta (LUT, ver diapositiva "Tablas de Consulta"): se calcula una única vez el
nuevo valor para cada uno de los 256 niveles y luego se indexa la imagen con la LUT.

Algoritmos:
  1. Estiramiento lineal / normalización del histograma   v = L (u - a) / (b - a)
     - a = u_min, b = u_max            (histograma normalizado)
     - a = percentil p, b = percentil 100-p  (estiramiento con recorte o "clipping")
  2. Estiramiento por tramos (piecewise stretching) con pendientes alpha, beta, gamma.
  3. Corrección gamma / función potencia  v = L (u/L)^g  (g<1 aclara, g>1 oscurece)
     con selección automática de g según la media; el resultado no garantiza una media exacta.
  4. Función logarítmica  v = L ln(1+u) / ln(1+L)
  5. Función sigmoide (seno)  f(x) = L/2 [1 + sin(a*pi*(x/L - 1/2)) / sin(a*pi/2)]

Además se incluyen funciones para medir exposición y contraste de una imagen.
"""
import cv2
import numpy as np

L = 255.0
LEVELS = np.arange(256, dtype=np.float64)


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def apply_lut(gray: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Aplica una LUT de 256 entradas (indexación NumPy = cv2.LUT)."""
    lut = np.clip(np.rint(lut), 0, 255).astype(np.uint8)
    return lut[gray]


def histogram(gray: np.ndarray) -> np.ndarray:
    """Histograma de 256 bins (frecuencias absolutas)."""
    return np.bincount(gray.ravel(), minlength=256)


def entropy(gray: np.ndarray) -> float:
    """Entropía de Shannon del histograma (bits). Máximo = 8 para 256 niveles equiprobables."""
    p = histogram(gray) / gray.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def image_stats(gray: np.ndarray) -> dict:
    """La media resume el brillo y la desviación estándar su dispersión. El rango entre los percentiles 2 y 98 reduce la influencia de extremos; las fracciones oscuras y claras ayudan a describir la exposición."""
    p2, p98 = np.percentile(gray, [2, 98])
    return {
        "media": float(gray.mean()),                 # brillo
        "std": float(gray.std()),                    # contraste RMS
        "p2": float(p2), "p98": float(p98),
        "rango_dinamico": float(p98 - p2),           # rango útil (robusto a outliers)
        "frac_oscuros": float((gray < 50).mean()),   # fracción de píxeles muy oscuros
        "frac_claros": float((gray > 205).mean()),   # fracción de píxeles muy claros
        "frac_saturados": float(((gray == 0) | (gray == 255)).mean()),
        "entropia": entropy(gray),
    }


# ----------------------------------------------------------------------------
# 1. Estiramiento lineal (normalización) y con recorte por percentiles
# ----------------------------------------------------------------------------
def stretch_lut(a: float, b: float) -> np.ndarray:
    """LUT de v = L (u - a)/(b - a), recortada a [0, L] (clipping en ambos lados)."""
    if b <= a:
        return LEVELS.copy()
    return np.clip(L * (LEVELS - a) / (b - a), 0, L)


def stretch_minmax(gray: np.ndarray) -> np.ndarray:
    """Histograma normalizado: a = u_min, b = u_max."""
    return apply_lut(gray, stretch_lut(float(gray.min()), float(gray.max())))


def stretch_percentile(gray: np.ndarray, p: float = 2.0) -> np.ndarray:
    """Estiramiento robusto: a y b son los percentiles p y 100-p (satura el p% de cada extremo)."""
    a, b = np.percentile(gray, [p, 100 - p])
    return apply_lut(gray, stretch_lut(a, b))


# ----------------------------------------------------------------------------
# 2. Estiramiento por tramos (diapositiva STRETCHING)
# ----------------------------------------------------------------------------
def piecewise_lut(a, b, alpha, beta, gamma_):
    """v = alpha*u (u<a); beta*(u-a)+Va (a<=u<b); gamma*(u-b)+Vb (u>=b), con Va=alpha*a, Vb=Va+beta*(b-a)."""
    va = alpha * a
    vb = va + beta * (b - a)
    lut = np.where(LEVELS < a, alpha * LEVELS,
                   np.where(LEVELS < b, beta * (LEVELS - a) + va, gamma_ * (LEVELS - b) + vb))
    return np.clip(lut, 0, L)


# ----------------------------------------------------------------------------
# 3. Corrección gamma (función potencia)
# ----------------------------------------------------------------------------
def gamma_lut(g: float) -> np.ndarray:
    return L * (LEVELS / L) ** g


def auto_gamma_value(gray: np.ndarray, target: float = 0.5) -> float:
    """Gamma que lleva la media normalizada a `target`: (m/L)^g = target -> g = ln(target)/ln(m/L)."""
    m = np.clip(gray.mean() / L, 1e-3, 1 - 1e-3)
    return float(np.clip(np.log(target) / np.log(m), 0.2, 5.0))


def gamma_correction(gray: np.ndarray, g: float = None) -> np.ndarray:
    """Si g es None se usa la gamma automática (adaptativa a la exposición de la imagen)."""
    g = auto_gamma_value(gray) if g is None else g
    return apply_lut(gray, gamma_lut(g))


# ----------------------------------------------------------------------------
# 4. Logarítmica y 5. sigmoide
# ----------------------------------------------------------------------------
def log_transform(gray: np.ndarray) -> np.ndarray:
    return apply_lut(gray, L * np.log1p(LEVELS) / np.log1p(L))


def sigmoid_lut(alpha: float = 0.8) -> np.ndarray:
    """Curva en S (seno): realza los tonos medios y comprime los extremos (0 < alpha <= 1)."""
    return L / 2 * (1 + np.sin(alpha * np.pi * (LEVELS / L - 0.5)) / np.sin(alpha * np.pi / 2))


def sigmoid_contrast(gray: np.ndarray, alpha: float = 0.8, prestretch: bool = True) -> np.ndarray:
    """Sigmoide aplicada (opcionalmente) tras un estiramiento a percentiles 1-99,
    de forma que la curva en S actúe sobre todo el rango [0, 255]."""
    g = stretch_percentile(gray, 1.0) if prestretch else gray
    return apply_lut(g, sigmoid_lut(alpha))


# ----------------------------------------------------------------------------
# Equivalentes de librería (para validar las implementaciones propias)
# ----------------------------------------------------------------------------
def opencv_minmax(gray: np.ndarray) -> np.ndarray:
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


# ----------------------------------------------------------------------------
# Métricas de mejora
# ----------------------------------------------------------------------------
def enhancement_metrics(orig: np.ndarray, out: np.ndarray) -> dict:
    s_in, s_out = image_stats(orig), image_stats(out)
    return {
        "media": s_out["media"],
        "std": s_out["std"],
        "ganancia_std": s_out["std"] / max(s_in["std"], 1e-6),   # >1 => más contraste
        "entropia": s_out["entropia"],
        "delta_entropia": s_out["entropia"] - s_in["entropia"],   # <0 => se pierden niveles
        "rango_dinamico": s_out["rango_dinamico"],
        "AMBE": abs(s_out["media"] - s_in["media"]),             # cambio de brillo medio
        "frac_saturados": s_out["frac_saturados"],                # píxeles "quemados" (0 o 255)
    }
