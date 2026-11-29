# Binarización y modificación de contraste en imágenes de clima

**Proyecto Visión por Computador · Parcial 1 · Universidad Politécnica Salesiana**

**Grupo 3:** Karla Méndez, Mario Salazar, Alejandro Coronel, Martin Martínez, Santiago Brito · **Docente:** MSc. Paulina Morillo

El proyecto aplica técnicas de preprocesamiento de imágenes con Python y OpenCV. Las implementaciones propias con NumPy se comparan con funciones de OpenCV sobre un conjunto de 280 fotografías del *Multi-class Weather Dataset*.

| Reto | Implementación propia | Librería | Resultado principal |
|---|---|---|---|
| 1. Escala de grises | `Y = 0.299R + 0.587G + 0.114B` (float32 y punto fijo Q15) | `cv2.cvtColor` | Punto fijo Q15 **idéntico bit a bit** a OpenCV (280/280); OpenCV ≈ 7× más rápido |
| 2. Contraste | Estiramiento min-max / con recorte, por tramos, gamma adaptativa, sigmoide (LUTs) | `cv2.normalize` | Gamma corrige la exposición; recorte y sigmoide dan ≈ 2.6× de contraste con rango estrecho |
| 3. Ecualización | Ecualización por CDF | `cv2.equalizeHist`, CLAHE | CLAHE (2, 8×8): detalle ×1.8 en sombras con AMBE 9 (vs 27 la global) |
| 4. Binarización | Valle del histograma, Otsu propio | `cv2.threshold` (Otsu, Triángulo), adaptativo | Otsu: mejor F1 de bordes (0.557) sin ajuste; Gauss + Otsu tiene 6× menos ruido |

---

## Estructura del repositorio

```
ProyectoVPC/
├── README.md
├── requirements.txt
├── data/
│   └── weather_subset/            # 4 clases × 70 imágenes + manifest.csv
├── src/                           # código reutilizable y comentado
│   ├── io_utils.py                # carga del dataset y metadatos (formato, bits, peso)
│   ├── grayscale.py               # Reto 1: RGB→gris (bucle, float, punto fijo) y tiempos
│   ├── contrast.py                # Reto 2: LUTs de contraste y métricas de mejora
│   ├── equalization.py            # Reto 3: ecualización propia, CLAHE, detalle por zonas
│   └── binarization.py            # Reto 4: valle, Otsu propio, métodos y métricas de bordes
├── notebooks/
│   ├── Proyecto_VC_Parcial1.ipynb # pipeline completo con análisis (ejecutado)
│   └── Proyecto_VC_Parcial1.html  # versión HTML del notebook
├── scripts/
│   └── prepare_dataset.py         # descarga de Kaggle y subconjunto de 70 imágenes por clase
├── results/
│   ├── figures/                   # figuras del notebook (PNG)
│   └── tables/                    # todas las métricas en CSV (por imagen y resúmenes)
├── presentacion/
│   └── Proyecto_VC_Parcial1.pptx
```

## Cómo reproducir

```bash
pip install -r requirements.txt

# 1) Opcional: descarga de Kaggle y reconstrucción del subconjunto (semilla 42)
python scripts/prepare_dataset.py            # o: --zip ruta/al/archivo.zip

# 2) Ejecución del pipeline completo (genera results/figures y results/tables)
jupyter nbconvert --to notebook --execute --inplace notebooks/Proyecto_VC_Parcial1.ipynb
jupyter nbconvert --to html notebooks/Proyecto_VC_Parcial1.ipynb
```

En **Google Colab** basta con abrir el notebook y ejecutar todo: la primera celda prepara el código y descarga el dataset.

El notebook tarda unos 2 minutos en un portátil. Probado con Python 3.10, OpenCV 4.13 y NumPy 2.2.

---

## Dataset: análisis exploratorio

**¿De qué se trata?** El *Multi-class Weather Dataset (MWD)* contiene fotografías de exteriores para reconocer automáticamente el clima. Tiene **4 clases**: *Cloudy*, *Rain*, *Shine* y *Sunrise*. El original tiene 1 125 imágenes (300 / 215 / 253 / 357). Se utilizó un subconjunto balanceado de **70 imágenes por clase (280 en total)**, tomado al azar con semilla 42. Antes del muestreo se descartaron 4 imágenes que no tenían 3 canales.

**¿Cómo se obtuvieron?** Lo publicó G. Ajayi (University of South Africa) en Mendeley Data en 2018 (doi:10.17632/4drtyfjtfy.1). Las imágenes se **recopilaron de Internet** y se etiquetaron manualmente, así que vienen de cámaras, resoluciones y niveles de compresión muy distintos. La versión de Kaggle ([pratik2901/multiclass-weather-dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)) solo reorganiza las carpetas. Licencia: CC BY 4.0.

**Características** (`results/tables/00_resumen_dataset.csv`):

| Clase | Imágenes | Tamaño medio (px) | Ancho mín–máx | Peso medio (KB) | Profundidad | Formato |
|---|---|---|---|---|---|---|
| Cloudy | 70 | 416 × 263 | 183–1920 | 34.5 | 24 bits (RGB 3×8) | JPEG 69 · PNG 1 |
| Rain | 70 | 611 × 403 | 188–3500 | 157.1 | 24 bits | JPEG 69 · PNG 1 |
| Shine | 70 | 432 × 298 | 158–1920 | 38.5 | 24 bits | JPEG 70 |
| Sunrise | 70 | 691 × 465 | 190–4261 | 171.6 | 24 bits | JPEG 70 |
| **Total** | **280** | **538 × 357** | 158–4261 | 100.4 (27.5 MB) | 24 bits | JPEG 278 · PNG 2 |

- Dos archivos con extensión `.jpg` son en realidad PNG. Se detectaron leyendo la cabecera del archivo, no la extensión.
- Los tamaños varían más de 20×. Por eso, en los retos 2–4 la imagen en gris se reescala a 512 px de lado mayor con `INTER_AREA`, para que las métricas sean comparables entre imágenes.

## Resultados por reto

### Reto 1: Escala de grises
- La versión **punto fijo Q15** `(9798R + 19235G + 3735B + 2¹⁴) >> 15` coincide bit a bit con `cv2.cvtColor` en las 280 imágenes. Se probaron Q14, Q15 y Q16; en este conjunto solo Q15 coincidió con OpenCV.
- La versión `float32` difiere como máximo en 1 nivel de gris (MAE ≈ 0.00001), por cómo se redondean los pesos.
- Tiempos (mediana): NumPy es ≈ 7× (float) y ≈ 14× (fijo) más lento que OpenCV, y ≈ 1 800× más rápido que un bucle Python.
- Si se aplica `COLOR_RGB2GRAY` sobre una imagen BGR, el MAE llega a 14–16 niveles en *Shine* y *Sunrise*.

### Reto 2: Contraste (10 subexpuestas, 10 sobreexpuestas, 10 de poco contraste)
| Grupo | Min-max | Percentil 2 % | Gamma adaptativa | Sigmoide α=0.8 |
|---|---|---|---|---|
| Subexpuestas (ganancia σ) | 1.09 | 1.54 | 1.14 (μ 52→112) | 1.55 |
| Sobreexpuestas | 1.22 | 1.58 | 1.39 (μ 185→139) | 1.63 |
| Poco contraste | 1.42 | **2.59** | 0.99 | **2.62** |

La gamma adaptativa es la mejor opción para problemas de **exposición** (satura menos del 2 % de los píxeles). El estiramiento con recorte y la sigmoide son mejores para problemas de **rango**. Ninguna LUT aumenta la entropía. El análisis de sensibilidad de *p*, γ y α está en `02_sensibilidad.csv`.

### Reto 3: Ecualización
- La ecualización propia coincide con `equalizeHist` en 279/280 imágenes.
- CLAHE se ajustó con una búsqueda en rejilla de 15 combinaciones (clip × tiles). Se eligió **clip 2, 8×8**.
- `equalizeHist` da ganancia σ 1.43–1.76, pero AMBE 22–38 y −0.18 bits de entropía. En las zonas claras de *Cloudy* y *Sunrise* reduce el detalle.
- CLAHE da detalle ×1.66–1.86 en zonas oscuras y ×1.43–1.57 en claras, con AMBE 7–11 y +0.1–0.35 bits de entropía. *Rain* es la clase más beneficiada.

### Reto 4: Binarización (9 técnicas, 280 imágenes)
| Técnica | F1 bordes | Manchas de ruido | η |
|---|---|---|---|
| Manual valle (clase) | 0.471 | 282 | 0.53 |
| Manual valle (imagen) | 0.491 | 269 | 0.60 |
| Manual óptimo (barrido) | 0.550 | 299 | 0.65 |
| Manual T=127 | 0.535 | 289 | 0.62 |
| **Otsu** | **0.557** | 313 | **0.71** |
| Triángulo | 0.446 | 200 | 0.50 |
| Gauss 5×5 + Otsu | 0.499 | **53** | 0.71 |
| CLAHE + Otsu | 0.553 | 482 | 0.69 |
| Adaptativo Gaussiano | 0.506 | 757 | — |

- El Otsu propio coincide con `cv2.THRESH_OTSU` en 280/280 imágenes.
- Otsu supera al umbral por valle de clase en el **70 %** de las imágenes y supera al mejor umbral fijo encontrado por barrido en aproximadamente la mitad de las imágenes, sin necesitar ningún ajuste.
- Conserva bien el contorno cielo/horizonte en *Sunrise* y *Shine*. Falla en degradados (*Cloudy*), con iluminación no uniforme y con objetos pequeños (el sol).
- **Métricas:** no hay máscaras de referencia, así que se usan métricas no supervisadas. El *F1 de bordes* compara el contorno binario con los bordes de Canny (±3 px). Las *manchas* son componentes conexas menores al 0.05 % del área. **η** = σ²_B/σ²_T.

## Conclusiones
1. Implementar desde cero permite verificar las librerías y entender sus detalles (redondeo Q15, orden BGR).
2. El histograma indica qué algoritmo usar: gamma para la exposición y estiramiento o sigmoide para el rango. Una LUT no crea información.
3. En escenas mixtas (cielo + suelo), la ecualización local (CLAHE) funciona mejor que la global.
4. Otsu es la mejor base automática para binarizar. Suavizar antes reduce el ruido. Los degradados del cielo son su límite.

**Limitaciones:** no hay *ground truth* de segmentación, las imágenes tienen compresión JPEG variable y las clases no tienen un objeto definido. **Trabajo futuro:** anotar máscaras cielo/suelo (IoU, Dice), probar Otsu multinivel, Sauvola o Niblack, y medir el efecto de CLAHE en un clasificador de clima.

## Referencias
1. Ajayi, G. (2018). *Multi-class Weather Dataset for Image Classification*. Mendeley Data, v1. doi:10.17632/4drtyfjtfy.1
2. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1), 62–66.
3. Gonzalez, R. C. & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
4. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, 474–485.
5. Zack, G. W., Rogers, W. E. & Latt, S. A. (1977). Automatic measurement of sister chromatid exchange frequency. *J. Histochem. Cytochem.*, 25(7).
6. ITU-R BT.601-7 (2011). Studio encoding parameters of digital television.
7. OpenCV 4.x documentation: Color conversions, Image Thresholding, Histogram Equalization.
8. Morillo, P. *Imagen Digital: Operaciones píxel a píxel*. Material de clase, Visión por Computador, UPS.


## Instalación y lectura de resultados

El proyecto necesita Python y pip. Las dependencias de `requirements.txt` incluyen NumPy para operaciones numéricas, OpenCV para procesamiento de imágenes, Matplotlib para gráficas, pandas para tablas, Pillow para metadatos, Jupyter/nbformat/nbconvert para el notebook y requests para descargar el dataset. Las dependencias se instalan desde la raíz del proyecto con `pip install -r requirements.txt`.

El subconjunto de 280 imágenes ya está incluido. El notebook `notebooks/Proyecto_VC_Parcial1.ipynb` puede ejecutarse en orden; también se puede consultar su versión HTML sin ejecutarlo. La [guía de ejecución](docs/guia_ejecucion.md) explica el entorno virtual y los comandos completos. **El script de preparación reemplaza la carpeta `data/weather_subset/`; se recomienda respaldar los archivos añadidos antes de reconstruirla.**

Las tablas están en `results/tables/` y las figuras en `results/figures/`. Para interpretar las métricas:

- **Ganancia de desviación estándar (σ):** cociente entre el contraste RMS de salida y el original; un valor mayor que 1 indica mayor dispersión de intensidades, pero no garantiza mejor calidad visual.
- **AMBE:** diferencia absoluta entre los brillos medios de salida y entrada; un valor pequeño indica menor cambio del brillo medio.
- **Entropía:** resume la distribución de intensidades y no mide por sí sola la calidad visual.
- **F1 de bordes:** combina precisión y cobertura comparando el contorno de la máscara con bordes de Canny, con tolerancia de 3 píxeles. Es una medida indirecta, no una comparación con máscaras anotadas.
- **Manchas pequeñas:** componentes blancas y negras menores al 0,05 % del área de la imagen; indican fragmentación según este criterio.
- **Separabilidad η:** proporción de varianza entre clases respecto a la varianza total para un umbral global; una separación estadística alta no asegura que las regiones correspondan a objetos reales.

En los resultados guardados, Otsu alcanza un F1 de bordes promedio de 0,557 y alrededor de 313 manchas; Gauss + Otsu reduce las manchas a unas 53 y obtiene un F1 de 0,499. La elección depende de si se priorizan los bordes o una menor fragmentación. La comparación principal de contraste se realiza en 30 imágenes seleccionadas; las comparaciones de ecualización y binarización usan las 280.
