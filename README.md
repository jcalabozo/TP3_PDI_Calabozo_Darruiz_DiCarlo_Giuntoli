# Trabajo Práctico N° 3 — Procesamiento de Imágenes I

Tecnicatura Universitaria en Inteligencia Artificial · FCEIA · Universidad Nacional de Rosario
Procesamiento de Imágenes I (IA 4.4) · 2026, 2° semestre

**Integrantes:** Josías Calabozo, Ismael Darruiz, Sebastián Di Carlo, Sharo Giuntoli

El trabajo resuelve el problema planteado en la [consigna](docs/TUIA_PDI_TP3_2026_C2.pdf), la detección de carril en los videos `ruta_1.mp4` y `ruta_2.mp4`:

- **A.** Detectar el carril por el que circula el auto, a partir de las dos líneas que lo delimitan.
- **B.** Generar y guardar cada video con las líneas del carril resaltadas en azul.

## Estructura del repositorio

```text
.
├── src/                        Código fuente
├── datos/                      Videos de entrada provistos por la cátedra
│   ├── ruta_1.mp4
│   └── ruta_2.mp4
├── docs/                       Consigna, ejemplos de la cátedra e informe
│   ├── TUIA_PDI_TP3_2026_C2.pdf
│   ├── ejemplo_leer_video.py   Cómo leer un video cuadro a cuadro
│   └── ejemplo_grabar_video.py Cómo leer un video y grabar otro
└── README.md
```

## Requisitos

- Python 3.14
- numpy 2.5.2
- opencv-contrib-python 5.0.0.93
- matplotlib 3.11.1

### Instalación

Desde la raíz del repositorio, en Git Bash (Windows):

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install numpy==2.5.2 opencv-contrib-python==5.0.0.93 matplotlib==3.11.1
```

En PowerShell, el entorno se activa con `.venv\Scripts\Activate.ps1`; en Linux o macOS, con `source .venv/bin/activate`.

## Ejecución

Pendiente: se completa con el comando del script cuando esté resuelto el problema.
