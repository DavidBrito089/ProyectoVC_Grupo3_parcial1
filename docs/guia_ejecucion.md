# Guía de ejecución

El proyecto compara técnicas de preprocesamiento de fotografías de clima. El notebook reúne los experimentos y guarda figuras y tablas en `results/`.

## Preparación

Desde la raíz del repositorio, con Python y pip instalados, crea un entorno virtual:

```bash
python -m venv .venv
```

En Windows PowerShell, actívalo e instala las dependencias:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En macOS o Linux, usa `source .venv/bin/activate` antes de instalar las dependencias. El proyecto se probó con Python 3.10, OpenCV 4.13 y NumPy 2.2.

## Datos

El repositorio incluye 280 imágenes en `data/weather_subset/`: 70 por clase. No necesitas volver a descargarlas para utilizar el subconjunto incluido.

Para reconstruirlo desde Kaggle, ejecuta `python scripts/prepare_dataset.py`. También puedes usar un ZIP local con `python scripts/prepare_dataset.py --zip ruta/al/archivo.zip`. La selección predeterminada utiliza la semilla 42 y 70 imágenes por clase.

**Atención:** el script elimina y reconstruye `data/weather_subset/`. Respalda primero cualquier archivo que hayas añadido en esa carpeta. La descarga requiere conexión a internet.

## Notebook y resultados

Abre `notebooks/Proyecto_VC_Parcial1.ipynb` en Jupyter y ejecuta las celdas en orden. También puedes ejecutarlo desde la raíz del proyecto:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Proyecto_VC_Parcial1.ipynb
```

La opción `--inplace` modifica el notebook al guardar las salidas. Las tablas se guardan en `results/tables/` y las figuras en `results/figures/`. Para consultar los resultados sin volver a ejecutar el código, abre `notebooks/Proyecto_VC_Parcial1.html` en un navegador.

Para exportar el notebook a HTML:

```bash
jupyter nbconvert --to html notebooks/Proyecto_VC_Parcial1.ipynb
```

Los tiempos y algunos resultados pueden variar según el equipo y las versiones de las bibliotecas.
