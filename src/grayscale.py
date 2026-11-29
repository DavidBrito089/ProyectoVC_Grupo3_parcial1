"""
grayscale.py  (Challenge 1)
---------------------------
Implementaciones propias de la conversión RGB -> escala de grises usando la
fórmula de luminancia de la recomendación ITU-R BT.601:

        Y = 0.299 R + 0.587 G + 0.114 B

Se incluyen tres variantes:
  * rgb_to_gray_loop   : bucle Python píxel a píxel (solo con fines didácticos, muy lenta).
  * rgb_to_gray_float  : operación matricial NumPy en punto flotante (producto punto
                         de cada píxel con el vector de pesos) + redondeo.
  * rgb_to_gray_fixed  : operación matricial NumPy en aritmética entera de punto fijo
                         (Q15: pesos multiplicados por 2^15 = 32768), que es la estrategia
                         que usa OpenCV 4.x internamente en cv2.cvtColor para uint8
                         (coeficientes 9798, 19235, 3735). Se verificó empíricamente que
                         reproduce a OpenCV bit a bit.
"""
import time

import cv2
import numpy as np

# Pesos BT.601 en el orden R, G, B
WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)

# Pesos en punto fijo con 15 bits de fracción: round(w * 2^15)
_SHIFT = 15
_W_FIXED = np.array([9798, 19235, 3735], dtype=np.uint32)  # suman 32768 = 2^15


def rgb_to_gray_loop(rgb: np.ndarray) -> np.ndarray:
    """Versión ingenua con dos bucles for (referencia didáctica de por qué vectorizar)."""
    h, w, _ = rgb.shape
    out = np.empty((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            r, g, b = rgb[i, j]
            out[i, j] = int(0.299 * r + 0.587 * g + 0.114 * b + 0.5)
    return out


def rgb_to_gray_float(rgb: np.ndarray) -> np.ndarray:
    """Producto matricial (H,W,3)·(3,) en float32, redondeo al entero más cercano y saturación."""
    y = rgb.astype(np.float32) @ WEIGHTS          # combinación lineal de los 3 canales
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def rgb_to_gray_fixed(rgb: np.ndarray) -> np.ndarray:
    """Convierte RGB con pesos enteros Q15; uint32 evita desbordamientos y 2^14 permite redondear antes de dividir por 2^15."""
    y = rgb.astype(np.uint32) @ _W_FIXED          # suma ponderada entera
    y = (y + (1 << (_SHIFT - 1))) >> _SHIFT       # +0.5 (redondeo) y división por 2^15
    return y.astype(np.uint8)


def opencv_gray(rgb: np.ndarray) -> np.ndarray:
    """Conversión de referencia de OpenCV (la imagen ya está en RGB)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Error absoluto medio, error máximo y % de píxeles idénticos entre dos imágenes."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"mae": float(d.mean()), "max_err": int(d.max()), "pct_iguales": float((d == 0).mean() * 100)}


def time_function(fn, img, repeats: int = 5) -> float:
    """Ejecuta primero un calentamiento y luego mide varias ejecuciones con perf_counter. Divide el tiempo transcurrido entre las repeticiones y lo convierte a milisegundos; el promedio reduce variaciones entre mediciones."""
    fn(img)  # calentamiento (evita contar asignaciones de memoria iniciales)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(img)
    return (time.perf_counter() - t0) / repeats * 1000.0
