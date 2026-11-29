# Guía de ejecución

El proyecto compara técnicas de preprocesamiento de fotografías de clima. El notebook reúne los experimentos y guarda figuras y tablas en `results/`.

## Preparación

Con Python y pip instalados, se crea un entorno virtual desde la raíz del repositorio:

```bash
python -m venv .venv
```

En Windows PowerShell, se activa el entorno y se instalan las dependencias:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En macOS o Linux, la activación se realiza con `source .venv/bin/activate` antes de instalar las dependencias. El proyecto se probó con Python 3.10, OpenCV 4.13 y NumPy 2.2.

## Datos

El repositorio incluye 280 imágenes en `data/weather_subset/`, con 70 por clase. No es necesario descargarlas de nuevo para utilizar el subconjunto incluido.

Para reconstruirlo desde Kaggle se ejecuta `python scripts/prepare_dataset.py`. También se puede utilizar un ZIP local con `python scripts/prepare_dataset.py --zip ruta/al/archivo.zip`. La selección predeterminada emplea la semilla 42 y 70 imágenes por clase.

**Atención:** el script elimina y reconstruye `data/weather_subset/`. Se recomienda respaldar los archivos añadidos a esa carpeta antes de ejecutarlo. La descarga requiere conexión a internet.

## Notebook y resultados

El archivo `notebooks/Proyecto_VC_Parcial1.ipynb` se puede abrir en Jupyter y ejecutar en orden. Desde la raíz del proyecto también se puede ejecutar con:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Proyecto_VC_Parcial1.ipynb
```

La opción `--inplace` modifica el notebook al guardar las salidas. Las tablas se guardan en `results/tables/` y las figuras en `results/figures/`. Los resultados también pueden consultarse sin ejecutar el código, abriendo `notebooks/Proyecto_VC_Parcial1.html` en un navegador.

Para exportar el notebook a HTML se utiliza:

```bash
jupyter nbconvert --to html notebooks/Proyecto_VC_Parcial1.ipynb
```

Los tiempos y algunos resultados pueden variar según el equipo y las versiones de las bibliotecas.
