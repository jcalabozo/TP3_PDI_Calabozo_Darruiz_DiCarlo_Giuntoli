# Trabajo Práctico N° 3 · Procesamiento de Imágenes I

Tecnicatura Universitaria en Inteligencia Artificial · FCEIA · Universidad Nacional de Rosario  
Procesamiento de Imágenes I (IA 4.4) · 2026, 2° semestre

**Integrantes:** Josías Calabozo, Ismael Darruiz, Sebastián Di Carlo, Sharo Giuntoli

El trabajo resuelve el problema de la [consigna](docs/TUIA_PDI_TP3_2026_C2.pdf), la detección de carril en los videos `ruta_1.mp4` y `ruta_2.mp4`:

- **A.** Detectar el carril por el que circula el auto, a partir de las dos líneas que lo delimitan.
- **B.** Generar y guardar cada video con las líneas del carril resaltadas en azul.

## Estructura

```text
.
├── src/          Código fuente
├── datos/        Videos de entrada de la cátedra
├── resultados/   Figuras y videos generados por el script
├── docs/         Consigna, ejemplos de la cátedra e informe
└── README.md
```

## Requisitos e instalación

- Python 3.14
- numpy 2.5.2
- opencv-contrib-python 5.0.0.93
- matplotlib 3.11.1

En Windows, con el lanzador `py` de python.org (Git Bash):

```bash
py -3.14 -m venv .venv
source .venv/Scripts/activate
python -m pip install numpy==2.5.2 opencv-contrib-python==5.0.0.93 matplotlib==3.11.1
```

En PowerShell, activar con `.venv\Scripts\Activate.ps1`. En Linux o macOS, crear el entorno con `python3.14 -m venv .venv` y activarlo con `source .venv/bin/activate`.

## Ejecución

Desde la raíz del repositorio:

```bash
python src/deteccion_carril.py
```

El script lee los videos de `datos/` y genera `resultados/`. Tiene tres partes:

1. **Parámetros y funciones.**
2. **Pasos intermedios.** Muestra cada paso con el primer frame de `ruta_1.mp4` y después recorre los dos videos completos para elegir los parámetros: el filtro de pendiente, el umbral de la transformada de Hough y la cantidad de frames del promedio temporal. En cada etapa imprime sus resultados y muestra una figura en una ventana, que también guarda; el script sigue al cerrarla.
3. **Resolución (ítems A y B).** Procesa los dos videos. Muestra cada uno en una ventana mientras lo procesa (con la tecla `q` se corta), graba el resultado en `resultados/ruta_1_carril.mp4` y `resultados/ruta_2_carril.mp4` y al final muestra una figura con tres frames de cada video de salida.

Sin contar el tiempo que las figuras queden abiertas, tarda alrededor de un minuto.

## Documentación

- [Informe PDF](docs/informe.pdf)
- [Fuente del informe](docs/informe.md)
- Ejemplos de la cátedra para leer y grabar un video: [ejemplo_leer_video.py](docs/ejemplo_leer_video.py) y [ejemplo_grabar_video.py](docs/ejemplo_grabar_video.py)
