"""Detección del carril en los videos ruta_1.mp4 y ruta_2.mp4."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ======================================================================================
# 1. PARÁMETROS Y FUNCIONES
# Rutas, parámetros de cada paso y funciones. El informe explica cómo se eligió cada uno.
# ======================================================================================

# Rutas relativas a la raíz del repositorio, desde donde se ejecuta el script.
CARPETA_VIDEOS = Path("datos")
CARPETA_SALIDA = Path("resultados")
VIDEOS = ["ruta_1", "ruta_2"]
VIDEO_DETALLE = "ruta_1"  # con su primer frame se muestra cada paso en detalle

# Bordes.
LADO_SUAVIZADO = 5  # lado del kernel gaussiano que se aplica antes de Canny
CANNY_BAJO = 50  # umbrales de histéresis de Canny
CANNY_ALTO = 150

# Región de interés: un trapecio, en fracciones del ancho y del alto del frame.
ROI_Y_ARRIBA = 0.60  # altura del lado de arriba
ROI_X_ARRIBA = (0.45, 0.55)  # extremos del lado de arriba
ROI_X_ABAJO = (0.05, 0.95)  # extremos del lado de abajo, sobre el borde inferior del frame

# Transformada de Hough probabilística.
HOUGH_UMBRAL = 30  # votos mínimos para aceptar un segmento
HOUGH_LARGO_MIN = 20  # largo mínimo de un segmento, en píxeles
HOUGH_HUECO_MAX = 100  # hueco máximo entre dos puntos para unirlos en un mismo segmento
UMBRALES_PRUEBA = [10, 20, 30, 40, 50, 60, 80]  # umbrales que se comparan para elegir el de arriba

# Pendiente de un segmento del carril, en valor absoluto.
PENDIENTE_MIN = 0.4
PENDIENTE_MAX = 2.0

# Promedio temporal.
FRAMES_PROMEDIO = 10  # cada recta que se dibuja es el promedio de las de los últimos frames
PROMEDIOS_PRUEBA = [1, 5, 10, 25]  # cantidades de frames que se comparan

LADOS = ["izquierda", "derecha"]

# Colores en BGR, el orden de OpenCV.
AZUL = (255, 0, 0)
VERDE = (0, 255, 0)
AMARILLO = (0, 255, 255)
ROJO = (0, 0, 255)
COLOR_LADO = {"izquierda": VERDE, "derecha": AMARILLO, "descartado": ROJO}
GROSOR_RECTA = 10  # grosor de las rectas del carril en el video de salida


# --- Funciones para mostrar imágenes --------------------------------------------------

def imshow(img, new_fig=False, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    """Muestra una imagen con matplotlib (función imshow de la Unidad 3, adaptada).

    Por defecto dibuja en la figura actual y sin barra de color, porque las
    figuras tienen varios paneles, y las imágenes de 8 bits se muestran con el
    rango completo, de 0 a 255.
    """
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    elif img.dtype == np.uint8:
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imshow(img, cmap="gray")
    plt.title(title)
    if not ticks:
        plt.xticks([])
        plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


def mostrar_frame(frame, titulo):
    """Muestra un frame de OpenCV, que está en BGR, pasándolo a RGB para matplotlib."""
    imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), title=titulo, color_img=True)


# --- Funciones de procesamiento -------------------------------------------------------

def abrir_video(nombre):
    """Abre un video de la carpeta de datos y verifica que se pueda leer."""
    ruta = CARPETA_VIDEOS / f"{nombre}.mp4"
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {ruta}")
    return cap


def bordes_canny(frame):
    """Bordes de un frame: grises, suavizado gaussiano y Canny."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(gris, (LADO_SUAVIZADO, LADO_SUAVIZADO), 0)
    return cv2.Canny(suavizada, CANNY_BAJO, CANNY_ALTO)


def vertices_roi(alto, ancho):
    """Vértices del trapecio de la región de interés, en píxeles."""
    y_arriba = int(ROI_Y_ARRIBA * alto)
    return np.array([
        (int(ROI_X_ABAJO[0] * ancho), alto),
        (int(ROI_X_ARRIBA[0] * ancho), y_arriba),
        (int(ROI_X_ARRIBA[1] * ancho), y_arriba),
        (int(ROI_X_ABAJO[1] * ancho), alto),
    ], dtype=np.int32)


def mascara_roi(alto, ancho):
    """Máscara con el trapecio de la región de interés en blanco y el resto en negro."""
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    cv2.fillPoly(mascara, [vertices_roi(alto, ancho)], 255)
    return mascara


def bordes_en_roi(frame, mascara):
    """Bordes de Canny del frame completo que quedan dentro de la región de interés."""
    return cv2.bitwise_and(bordes_canny(frame), mascara)


def segmentos_hough(bordes, umbral=HOUGH_UMBRAL):
    """Segmentos (x1, y1, x2, y2) que encuentra la transformada de Hough probabilística en una imagen de bordes."""
    lineas = cv2.HoughLinesP(bordes, 1, np.pi / 180, umbral, np.array([]),
                             minLineLength=HOUGH_LARGO_MIN, maxLineGap=HOUGH_HUECO_MAX)
    if lineas is None:  # Hough no encontró ningún segmento
        return []
    segmentos = []
    # reshape deja una fila de 4 valores por segmento.
    for x1, y1, x2, y2 in lineas.reshape(-1, 4):
        segmentos.append((int(x1), int(y1), int(x2), int(y2)))
    return segmentos


def pendiente(segmento):
    """Pendiente de un segmento; infinita si es vertical."""
    x1, y1, x2, y2 = segmento
    if x1 == x2:
        return np.inf
    return (y2 - y1) / (x2 - x1)


def lado_del_segmento(segmento, con_filtro=True):
    """Lado del carril al que pertenece un segmento según su pendiente, o 'descartado'.

    En la imagen, la y crece hacia abajo: la línea izquierda del carril sube
    hacia la derecha y su pendiente es negativa; la de la derecha, positiva.
    El filtro descarta además los segmentos casi horizontales y casi verticales.
    """
    m = pendiente(segmento)
    if m == 0 or m == np.inf:  # horizontal o vertical: la pendiente no tiene signo
        return "descartado"
    if con_filtro and not PENDIENTE_MIN <= abs(m) <= PENDIENTE_MAX:
        return "descartado"
    if m < 0:
        return "izquierda"
    return "derecha"


def contar_por_lado(segmentos):
    """Cantidad de segmentos de cada lado y de descartados."""
    cantidad = {"izquierda": 0, "derecha": 0, "descartado": 0}
    for segmento in segmentos:
        cantidad[lado_del_segmento(segmento)] += 1
    return cantidad


def recta_promedio(segmentos, lado, con_filtro=True):
    """Recta (pendiente, ordenada al origen) de un lado: el promedio de las de sus segmentos.

    Devuelve None si no hay ningún segmento de ese lado.
    """
    rectas = []
    for segmento in segmentos:
        if lado_del_segmento(segmento, con_filtro) == lado:
            m = pendiente(segmento)
            x1, y1, _, _ = segmento
            rectas.append((m, y1 - m * x1))  # ordenada al origen: b = y - m·x
    if not rectas:
        return None
    return np.mean(rectas, axis=0)


def promedio_ultimos(rectas, cantidad):
    """Promedio de las últimas rectas de una lista: es el promedio temporal."""
    return np.mean(rectas[-cantidad:], axis=0)


def rectas_suavizadas(rectas, cantidad):
    """Recta que se dibuja en cada frame si se promedian las últimas 'cantidad' rectas."""
    suaves = []
    for i in range(len(rectas)):
        suaves.append(promedio_ultimos(rectas[:i + 1], cantidad))
    return suaves


def x_en(recta, y):
    """Coordenada x en la que una recta (pendiente, ordenada) pasa por la altura y."""
    m, b = recta
    return (y - b) / m


def salto_medio(rectas, alto):
    """Cuánto se mueve en promedio, de un frame al siguiente, el punto donde la recta corta el borde inferior."""
    x_base = [x_en(recta, alto) for recta in rectas]
    return np.mean(np.abs(np.diff(x_base)))


# --- Funciones para dibujar -----------------------------------------------------------

def dibujar_segmentos(img, segmentos):
    """Dibuja cada segmento con el color de su lado (o rojo si se descarta)."""
    for x1, y1, x2, y2 in segmentos:
        color = COLOR_LADO[lado_del_segmento((x1, y1, x2, y2))]
        cv2.line(img, (x1, y1), (x2, y2), color, 2)


def dibujar_recta(img, recta, color=AZUL, grosor=GROSOR_RECTA):
    """Dibuja una recta desde el borde inferior del frame hasta el lado de arriba de la región de interés."""
    alto = img.shape[0]
    y_arriba = int(ROI_Y_ARRIBA * alto)
    punto_abajo = (int(x_en(recta, alto)), alto)
    punto_arriba = (int(x_en(recta, y_arriba)), y_arriba)
    cv2.line(img, punto_abajo, punto_arriba, color, grosor)


def dibujar_carril(frame, rectas):
    """Frame con las rectas del carril en azul, sumadas como una capa que deja ver la pintura de abajo."""
    capa = np.zeros_like(frame)
    for recta in rectas:
        dibujar_recta(capa, recta)
    # Con pesos 1 y 1, la capa suma azul donde hay recta y deja el resto del frame igual.
    return cv2.addWeighted(frame, 1, capa, 1, 0)


# ======================================================================================
# 2. PASOS INTERMEDIOS
# Muestra cada paso con el primer frame de ruta_1, incluidos dos intentos que se
# descartan, y analiza los dos videos completos para elegir los parámetros.
# ======================================================================================

CARPETA_SALIDA.mkdir(exist_ok=True)

print("=== Videos ===")
for nombre in VIDEOS:
    cap = abrir_video(nombre)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{nombre}: {ancho} x {alto} píxeles, {fps} frames por segundo, {n_frames} frames ({n_frames / fps:.1f} s)")
    cap.release()

# --- 2.1 Frame de detalle y bordes ----------------------------------------------------
cap = abrir_video(VIDEO_DETALLE)
ret, frame = cap.read()
cap.release()
alto, ancho = frame.shape[:2]
mitad = alto // 2  # algunas figuras muestran solo la mitad de abajo, para ver la ruta más grande
print(f"\n=== Detalle del primer frame de {VIDEO_DETALLE} ===")

bordes = bordes_canny(frame)

plt.figure(figsize=(14, 4.5))
plt.subplot(121)
mostrar_frame(frame, f"Primer frame de {VIDEO_DETALLE}")
plt.subplot(122)
imshow(bordes, title=f"Bordes de Canny ({CANNY_BAJO}, {CANNY_ALTO})")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "01_bordes.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Primer intento: Hough sobre todos los bordes del frame ---------------------------
segmentos_todo = segmentos_hough(bordes)
por_lado = contar_por_lado(segmentos_todo)
print(f"\nPrimer intento, Hough sobre todo el frame: {len(segmentos_todo)} segmentos")
for lado in LADOS + ["descartado"]:
    print(f"  {lado}: {por_lado[lado]}")

intento_1 = frame.copy()
dibujar_segmentos(intento_1, segmentos_todo)
for lado in LADOS:
    dibujar_recta(intento_1, recta_promedio(segmentos_todo, lado), grosor=3)
plt.figure(figsize=(9, 5))
mostrar_frame(intento_1, f"Hough sobre todo el frame: {len(segmentos_todo)} segmentos y su promedio por lado (azul)")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "02_intento_sin_region.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Región de interés ----------------------------------------------------------------
mascara = mascara_roi(alto, ancho)
bordes_roi = cv2.bitwise_and(bordes, mascara)
print("\nVértices de la región de interés (x, y):")
for x, y in vertices_roi(alto, ancho):
    print(f"  ({x}, {y})")
print(f"Píxeles de borde: {np.count_nonzero(bordes)} en todo el frame, "
      f"{np.count_nonzero(bordes_roi)} dentro de la región de interés")

plt.figure(figsize=(12, 3.5))
plt.subplot(121)
imshow(mascara, title="Máscara de la región de interés")
plt.subplot(122)
mostrar_frame(cv2.bitwise_and(frame, frame, mask=mascara), "Frame dentro de la región de interés")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "03_region_de_interes.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Segundo intento: aplicar la máscara antes de Canny -------------------------------
# Al enmascarar el frame, el contorno del trapecio pasa a ser un borde más.
bordes_antes = bordes_canny(cv2.bitwise_and(frame, frame, mask=mascara))
segmentos_antes = segmentos_hough(bordes_antes)

# Lo que se usa: Canny sobre el frame completo y la máscara sobre los bordes.
segmentos = segmentos_hough(bordes_roi)

print(f"\nSegundo intento, máscara antes de Canny: {len(segmentos_antes)} segmentos")
print(f"Máscara después de Canny: {len(segmentos)} segmentos")
print("Punto donde la recta promedio corta el borde inferior del frame:")
for lado in LADOS:
    x_antes = x_en(recta_promedio(segmentos_antes, lado), alto)
    x_despues = x_en(recta_promedio(segmentos, lado), alto)
    print(f"  {lado}: x = {x_antes:.0f} con la máscara antes, x = {x_despues:.0f} con la máscara después")

plt.figure(figsize=(14, 7))
plt.subplot(221)
imshow(bordes_antes[mitad:], title="Máscara antes de Canny: bordes")
plt.subplot(222)
intento_2 = frame.copy()
dibujar_segmentos(intento_2, segmentos_antes)
mostrar_frame(intento_2[mitad:], f"Máscara antes de Canny: {len(segmentos_antes)} segmentos")
plt.subplot(223)
imshow(bordes_roi[mitad:], title="Máscara después de Canny: bordes")
plt.subplot(224)
con_segmentos = frame.copy()
dibujar_segmentos(con_segmentos, segmentos)
mostrar_frame(con_segmentos[mitad:], f"Máscara después de Canny: {len(segmentos)} segmentos")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "04_mascara_antes_o_despues.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Segmentos de cada lado y una recta por lado --------------------------------------
por_lado = contar_por_lado(segmentos)
print(f"\nSegmentos en la región de interés: {por_lado['izquierda']} a la izquierda, "
      f"{por_lado['derecha']} a la derecha y {por_lado['descartado']} descartados")
for lado in LADOS:
    print(f"\nSegmentos de la {lado}:")
    print("  x1   y1   x2   y2  pendiente")
    for segmento in sorted(segmentos):
        if lado_del_segmento(segmento) == lado:
            x1, y1, x2, y2 = segmento
            print(f"{x1:4d} {y1:4d} {x2:4d} {y2:4d} {pendiente(segmento):10.2f}")

print("\nRecta de cada lado (promedio de sus segmentos):")
rectas_detalle = []
for lado in LADOS:
    recta = recta_promedio(segmentos, lado)
    print(f"  {lado}: pendiente {recta[0]:.3f} y ordenada {recta[1]:.1f}; "
          f"x = {x_en(recta, alto):.0f} en el borde inferior")
    rectas_detalle.append(recta)

plt.figure(figsize=(14, 4.5))
plt.subplot(121)
mostrar_frame(con_segmentos, "Segmentos: izquierda (verde) y derecha (amarillo)")
plt.subplot(122)
mostrar_frame(dibujar_carril(frame, rectas_detalle), "Una recta por lado")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "05_segmentos_y_rectas.png", dpi=120, bbox_inches="tight")
plt.show()

# --- 2.2 Los dos videos completos con cada umbral de Hough ----------------------------
# Para cada umbral cuenta en cuántos frames falta un lado. Con el umbral elegido guarda
# además la recta de cada frame y el frame con más segmentos descartados por su pendiente.
print(f"\nRecorriendo los dos videos completos con {len(UMBRALES_PRUEBA)} umbrales de Hough...")
filas_umbral = []  # filas de la tabla de umbrales, que se imprime más abajo
rectas_por_frame = {}
altos = {}
n_frames = {}
caso_cantidad = 0  # frame con más segmentos descartados, en los dos videos
caso_video = None
caso_numero = None
caso_frame = None
caso_segmentos = None
for nombre in VIDEOS:
    cap = abrir_video(nombre)
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    mascara = mascara_roi(alto, ancho)
    frames_sin_lado = {}
    cantidad_segmentos = {}
    cantidad_descartados = {}
    for umbral in UMBRALES_PRUEBA:
        frames_sin_lado[umbral] = {"izquierda": 0, "derecha": 0}
        cantidad_segmentos[umbral] = 0
        cantidad_descartados[umbral] = 0
    rectas_por_frame[nombre] = {"izquierda": [], "derecha": []}
    numero = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        bordes_roi = bordes_en_roi(frame, mascara)
        for umbral in UMBRALES_PRUEBA:
            segmentos = segmentos_hough(bordes_roi, umbral)
            descartados = contar_por_lado(segmentos)["descartado"]
            cantidad_segmentos[umbral] += len(segmentos)
            cantidad_descartados[umbral] += descartados
            for lado in LADOS:
                recta = recta_promedio(segmentos, lado)
                if recta is None:
                    frames_sin_lado[umbral][lado] += 1
                elif umbral == HOUGH_UMBRAL:
                    rectas_por_frame[nombre][lado].append(recta)
            if umbral == HOUGH_UMBRAL and descartados > caso_cantidad:
                caso_cantidad = descartados
                caso_video = nombre
                caso_numero = numero
                caso_frame = frame.copy()
                caso_segmentos = segmentos
        numero += 1
    cap.release()
    altos[nombre] = alto
    n_frames[nombre] = numero
    for umbral in UMBRALES_PRUEBA:
        filas_umbral.append(f"{nombre:6s}  {umbral:6d}  {frames_sin_lado[umbral]['izquierda']:20d}  "
                            f"{frames_sin_lado[umbral]['derecha']:18d}  {cantidad_segmentos[umbral] / numero:19.1f}  "
                            f"{cantidad_descartados[umbral]:11d}")

# --- Rectas de cada frame con el umbral elegido ---------------------------------------
print(f"\n=== Rectas de cada frame con el umbral elegido ({HOUGH_UMBRAL}) ===")
for nombre in VIDEOS:
    rectas_video = rectas_por_frame[nombre]
    print(f"{nombre}: recta izquierda en {len(rectas_video['izquierda'])} de {n_frames[nombre]} frames, "
          f"derecha en {len(rectas_video['derecha'])}")
    for lado in LADOS:
        pendientes = [recta[0] for recta in rectas_video[lado]]
        print(f"  {lado}: pendiente de {min(pendientes):.2f} a {max(pendientes):.2f}")
    # Punto donde se cruzan las dos rectas promedio de todo el video.
    m_izq, b_izq = np.mean(rectas_video["izquierda"], axis=0)
    m_der, b_der = np.mean(rectas_video["derecha"], axis=0)
    x_cruce = (b_der - b_izq) / (m_izq - m_der)
    y_cruce = m_izq * x_cruce + b_izq
    print(f"  cruce de las rectas: x = {x_cruce:.0f}, y = {y_cruce:.0f} "
          f"(lado de arriba de la región: y = {int(ROI_Y_ARRIBA * altos[nombre])})")

# --- Filtro de pendiente: el frame con más segmentos descartados ----------------------
print(f"\n=== Filtro de pendiente: frame {caso_numero} de {caso_video}, con {caso_cantidad} segmentos descartados ===")
print("  x1   y1   x2   y2  pendiente")
for segmento in sorted(caso_segmentos):
    if lado_del_segmento(segmento) == "descartado":
        x1, y1, x2, y2 = segmento
        print(f"{x1:4d} {y1:4d} {x2:4d} {y2:4d} {pendiente(segmento):10.2f}")

imagen_sin_filtro = caso_frame.copy()
dibujar_segmentos(imagen_sin_filtro, caso_segmentos)
imagen_con_filtro = imagen_sin_filtro.copy()
print("Pendiente de la recta de cada lado en ese frame:")
for lado in LADOS:
    # Sin el filtro, los segmentos se separan solo por el signo de la pendiente.
    recta_sin_filtro = recta_promedio(caso_segmentos, lado, con_filtro=False)
    recta_con_filtro = recta_promedio(caso_segmentos, lado)
    print(f"  {lado}: {recta_sin_filtro[0]:.2f} sin el filtro, {recta_con_filtro[0]:.2f} con el filtro")
    dibujar_recta(imagen_sin_filtro, recta_sin_filtro, grosor=3)
    dibujar_recta(imagen_con_filtro, recta_con_filtro, grosor=3)

plt.figure(figsize=(14, 4.5))
plt.subplot(121)
mostrar_frame(imagen_sin_filtro, "Sin el filtro: los segmentos descartados (rojo) entran al promedio")
plt.subplot(122)
mostrar_frame(imagen_con_filtro, f"Con el filtro de pendiente: frame {caso_numero} de {caso_video}")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "06_filtro_de_pendiente.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Umbral de Hough ------------------------------------------------------------------
print("\n=== Umbral de Hough ===")
print("Video   Umbral  Frames sin izquierda  Frames sin derecha  Segmentos por frame  Descartados")
for fila in filas_umbral:
    print(fila)
print(f"Umbral elegido: {HOUGH_UMBRAL}")

# --- Promedio temporal ----------------------------------------------------------------
print("\n=== Promedio temporal ===")
print("Movimiento medio entre frames, en px, del punto donde la recta corta el borde inferior:")
encabezado = "Video   Lado       "
for cantidad in PROMEDIOS_PRUEBA:
    encabezado += f"{cantidad:4d} frames"
print(encabezado)
for nombre in VIDEOS:
    for lado in LADOS:
        fila = f"{nombre:6s}  {lado:9s}  "
        for cantidad in PROMEDIOS_PRUEBA:
            suaves = rectas_suavizadas(rectas_por_frame[nombre][lado], cantidad)
            fila += f"{salto_medio(suaves, altos[nombre]):11.1f}"
        print(fila)
# El promedio de las últimas N rectas muestra, en promedio, dónde estaba la línea (N - 1) / 2 frames antes.
fila = "Atraso, en frames  "
for cantidad in PROMEDIOS_PRUEBA:
    fila += f"{(cantidad - 1) / 2:11.1f}"
print(fila)

plt.figure(figsize=(14, 7))
panel = 1
for nombre in VIDEOS:
    for lado in LADOS:
        plt.subplot(2, 2, panel)
        rectas_lado = rectas_por_frame[nombre][lado]
        x_detectadas = [x_en(recta, altos[nombre]) for recta in rectas_lado]
        x_dibujadas = [x_en(recta, altos[nombre]) for recta in rectas_suavizadas(rectas_lado, FRAMES_PROMEDIO)]
        plt.plot(x_detectadas, color="gray", linewidth=1, label="Recta de cada frame")
        plt.plot(x_dibujadas, color="blue", label=f"Promedio de {FRAMES_PROMEDIO} frames")
        plt.title(f"{nombre}, {lado}")
        plt.xlabel("Frame")
        plt.ylabel("x en el borde inferior (px)")
        plt.legend(fontsize=9)
        panel += 1
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "07_promedio_temporal.png", dpi=120, bbox_inches="tight")
plt.show()


# ======================================================================================
# 3. RESOLUCIÓN (ÍTEMS A Y B)
# Procesa cada video frame a frame, lo muestra y graba el video con las rectas del carril.
# ======================================================================================

print("\n=== Videos con el carril (ítems A y B) ===")
capturas = []  # tres frames de cada video de salida, para la figura final
for nombre in VIDEOS:
    cap = abrir_video(nombre)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mascara = mascara_roi(alto, ancho)
    ruta_salida = CARPETA_SALIDA / f"{nombre}_carril.mp4"
    out = cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    rectas = {"izquierda": [], "derecha": []}  # recta de cada frame, para el promedio temporal
    numero = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # --- Procesamiento: bordes en la región de interés, segmentos y una recta por lado ---
        segmentos = segmentos_hough(bordes_en_roi(frame, mascara))
        rectas_a_dibujar = []
        for lado in LADOS:
            recta = recta_promedio(segmentos, lado)
            if recta is not None:  # si falta, se dibuja el promedio de las rectas anteriores
                rectas[lado].append(recta)
            if rectas[lado]:
                rectas_a_dibujar.append(promedio_ultimos(rectas[lado], FRAMES_PROMEDIO))
        frame = dibujar_carril(frame, rectas_a_dibujar)

        if numero in (total // 4, total // 2, 3 * total // 4):
            capturas.append((nombre, numero, frame))

        # --- Muestro por pantalla y grabo el frame -------------------------------------
        cv2.imshow(f"Carril detectado en {nombre} (q para salir)", frame)
        out.write(frame)
        numero += 1
        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"{nombre}: {numero} frames procesados, con recta izquierda en {len(rectas['izquierda'])} "
          f"y derecha en {len(rectas['derecha'])}")
    print(f"  video guardado en: {ruta_salida}")

# --- Resultado: tres frames de cada video de salida -----------------------------------
plt.figure(figsize=(15, 6.8))
panel = 1
for nombre, numero, captura in capturas:
    plt.subplot(2, 3, panel)
    mostrar_frame(captura, f"{nombre}, frame {numero}")
    panel += 1
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "08_resultado.png", dpi=120, bbox_inches="tight")
plt.show()

print(f"\nFiguras y videos guardados en: {CARPETA_SALIDA}")
