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
GROSOR_RECTA = 8  # grosor de las rectas del carril en el video de salida


# --- Funciones para mostrar imágenes --------------------------------------------------

def imshow(img, new_fig=False, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    """Muestra una imagen con matplotlib (función imshow de la Unidad 3).

    Tiene los mismos cambios que en el TP2: por defecto dibuja en la figura
    actual y sin barra de color, porque las figuras tienen varios paneles, y las
    imágenes de 8 bits se muestran con el rango completo, de 0 a 255.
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


def lado_del_segmento(segmento):
    """Lado del carril al que pertenece un segmento según su pendiente, o 'descartado'.

    En la imagen, la y crece hacia abajo: la línea izquierda del carril sube
    hacia la derecha y su pendiente es negativa; la de la derecha, positiva.
    """
    m = pendiente(segmento)
    if not PENDIENTE_MIN <= abs(m) <= PENDIENTE_MAX:
        return "descartado"
    if m < 0:
        return "izquierda"
    return "derecha"


def recta_promedio(segmentos, lado):
    """Recta (pendiente, ordenada al origen) de un lado: el promedio de las de sus segmentos.

    Devuelve None si no hay ningún segmento de ese lado.
    """
    rectas = []
    for segmento in segmentos:
        if lado_del_segmento(segmento) == lado:
            m = pendiente(segmento)
            x1, y1, _, _ = segmento
            rectas.append((m, y1 - m * x1))  # ordenada al origen: b = y - m·x
    if not rectas:
        return None
    return np.mean(rectas, axis=0)


def promedio_ultimos(rectas, cantidad):
    """Promedio de las últimas rectas de una lista: es el promedio temporal."""
    return np.mean(rectas[-cantidad:], axis=0)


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


# ======================================================================================
# 2. PASOS INTERMEDIOS CON UN FRAME
# Muestra cada paso con el primer frame de ruta_1, incluidos dos intentos que se descartan.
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

# --- Frame de detalle y bordes --------------------------------------------------------
cap = abrir_video(VIDEO_DETALLE)
ret, frame = cap.read()
cap.release()
alto, ancho = frame.shape[:2]
zona = slice(alto // 2, alto)  # mitad de abajo del frame, para ver la ruta más grande

bordes = bordes_canny(frame)
print(f"\n=== Detalle del primer frame de {VIDEO_DETALLE} ===")
print(f"Píxeles de borde en todo el frame: {np.count_nonzero(bordes)}")

plt.figure(figsize=(15, 3.5))
plt.subplot(131)
mostrar_frame(frame, f"Primer frame de {VIDEO_DETALLE}")
plt.subplot(132)
imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), title="En grises")
plt.subplot(133)
imshow(bordes, title=f"Bordes de Canny ({CANNY_BAJO}, {CANNY_ALTO})")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "01_bordes.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Primer intento: Hough sobre todos los bordes del frame ---------------------------
segmentos_todo = segmentos_hough(bordes)
print(f"\nPrimer intento, Hough sobre todo el frame: {len(segmentos_todo)} segmentos")
for lado in LADOS + ["descartado"]:
    cantidad = sum(1 for segmento in segmentos_todo if lado_del_segmento(segmento) == lado)
    print(f"  {lado}: {cantidad}")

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
print("\nVértices de la región de interés (x, y):")
for x, y in vertices_roi(alto, ancho):
    print(f"  ({x}, {y})")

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
bordes_roi = cv2.bitwise_and(bordes, mascara)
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
imshow(bordes_antes[zona], title="Máscara antes de Canny: bordes")
plt.subplot(222)
intento_2 = frame.copy()
dibujar_segmentos(intento_2, segmentos_antes)
mostrar_frame(intento_2[zona], f"Máscara antes de Canny: {len(segmentos_antes)} segmentos")
plt.subplot(223)
imshow(bordes_roi[zona], title="Máscara después de Canny: bordes")
plt.subplot(224)
con_segmentos = frame.copy()
dibujar_segmentos(con_segmentos, segmentos)
mostrar_frame(con_segmentos[zona], f"Máscara después de Canny: {len(segmentos)} segmentos")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "04_mascara_antes_o_despues.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Segmentos de cada lado y una recta por lado --------------------------------------
print("\nSegmentos dentro de la región de interés:")
print("  x1   y1   x2   y2  pendiente  lado")
for segmento in sorted(segmentos):
    x1, y1, x2, y2 = segmento
    print(f"{x1:4d} {y1:4d} {x2:4d} {y2:4d} {pendiente(segmento):10.2f}  {lado_del_segmento(segmento)}")

print("\nRecta de cada lado (promedio de sus segmentos):")
con_rectas = frame.copy()
for lado in LADOS:
    recta = recta_promedio(segmentos, lado)
    print(f"  {lado}: pendiente {recta[0]:.3f}, ordenada al origen {recta[1]:.1f}; "
          f"pasa por x = {x_en(recta, alto):.0f} en el borde inferior")
    dibujar_recta(con_rectas, recta)

plt.figure(figsize=(14, 4.5))
plt.subplot(121)
mostrar_frame(con_segmentos, "Segmentos: izquierda (verde) y derecha (amarillo)")
plt.subplot(122)
mostrar_frame(con_rectas, "Una recta por lado")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "05_segmentos_y_rectas.png", dpi=120, bbox_inches="tight")
plt.show()


# ======================================================================================
# 3. UMBRAL DE HOUGH
# Recorre los dos videos con varios umbrales y cuenta en cuántos frames falta un lado.
# ======================================================================================

print("\n=== Umbral de Hough ===")
print("Video   Umbral  Frames sin izquierda  Frames sin derecha  Segmentos por frame  Descartados")
for nombre in VIDEOS:
    cap = abrir_video(nombre)
    mascara = mascara_roi(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    frames_sin_lado = {umbral: {"izquierda": 0, "derecha": 0} for umbral in UMBRALES_PRUEBA}
    cantidad_segmentos = {umbral: 0 for umbral in UMBRALES_PRUEBA}
    cantidad_descartados = {umbral: 0 for umbral in UMBRALES_PRUEBA}
    n_frames = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        n_frames += 1
        bordes_roi = cv2.bitwise_and(bordes_canny(frame), mascara)
        for umbral in UMBRALES_PRUEBA:
            segmentos = segmentos_hough(bordes_roi, umbral)
            cantidad_segmentos[umbral] += len(segmentos)
            for segmento in segmentos:
                if lado_del_segmento(segmento) == "descartado":
                    cantidad_descartados[umbral] += 1
            for lado in LADOS:
                if recta_promedio(segmentos, lado) is None:
                    frames_sin_lado[umbral][lado] += 1
    cap.release()
    for umbral in UMBRALES_PRUEBA:
        print(f"{nombre:6s}  {umbral:6d}  {frames_sin_lado[umbral]['izquierda']:20d}  "
              f"{frames_sin_lado[umbral]['derecha']:18d}  {cantidad_segmentos[umbral] / n_frames:19.1f}  "
              f"{cantidad_descartados[umbral]:11d}")
print(f"Umbral elegido: {HOUGH_UMBRAL}")


# ======================================================================================
# 4. VIDEOS (ÍTEMS A Y B)
# Procesa cada video frame a frame, lo muestra y graba el video con las rectas del carril.
# ======================================================================================

print("\n=== Videos con el carril (ítems A y B) ===")
resultados = {}
for nombre in VIDEOS:
    cap = abrir_video(nombre)
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mascara = mascara_roi(alto, ancho)
    ruta_salida = CARPETA_SALIDA / f"{nombre}_carril.mp4"
    out = cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    detectadas = {"izquierda": [], "derecha": []}  # recta de cada frame, sin promediar en el tiempo
    dibujadas = {"izquierda": [], "derecha": []}  # recta que se dibuja en cada frame
    frames_sin_lado = {"izquierda": 0, "derecha": 0}
    descartados = 0  # segmentos descartados por su pendiente, en todo el video
    mas_descartes = {"cantidad": 0}  # frame con más segmentos descartados
    capturas = []  # tres frames del video de salida, para la figura final
    numero = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # --- Procesamiento: bordes, región de interés y segmentos ----------------------
        bordes_roi = cv2.bitwise_and(bordes_canny(frame), mascara)
        segmentos = segmentos_hough(bordes_roi)

        descartados_frame = sum(1 for segmento in segmentos if lado_del_segmento(segmento) == "descartado")
        descartados += descartados_frame
        if descartados_frame > mas_descartes["cantidad"]:
            mas_descartes = {"cantidad": descartados_frame, "numero": numero,
                             "frame": frame.copy(), "segmentos": segmentos}

        # --- Una recta por lado, promediada con las de los frames anteriores -----------
        for lado in LADOS:
            recta = recta_promedio(segmentos, lado)
            if recta is None:
                frames_sin_lado[lado] += 1  # se sigue con las rectas de los frames anteriores
            else:
                detectadas[lado].append(recta)
            if detectadas[lado]:
                recta_suave = promedio_ultimos(detectadas[lado], FRAMES_PROMEDIO)
                dibujadas[lado].append(recta_suave)
                dibujar_recta(frame, recta_suave)

        if numero in (n_frames // 4, n_frames // 2, 3 * n_frames // 4):
            capturas.append((numero, frame.copy()))

        # --- Muestro por pantalla y grabo el frame -------------------------------------
        cv2.imshow(f"Carril detectado en {nombre} (q para salir)", frame)
        out.write(frame)
        numero += 1
        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n{nombre}: {numero} frames procesados")
    for lado in LADOS:
        pendientes = [recta[0] for recta in detectadas[lado]]
        print(f"  {lado}: sin detectar en {frames_sin_lado[lado]} frames; "
              f"pendiente de {min(pendientes):.2f} a {max(pendientes):.2f}")
        print(f"    movimiento medio entre frames en el borde inferior: {salto_medio(detectadas[lado], alto):.1f} px "
              f"sin promediar, {salto_medio(dibujadas[lado], alto):.1f} px con el promedio de {FRAMES_PROMEDIO} frames")
    print(f"  Segmentos descartados por su pendiente: {descartados}")

    # Punto donde se cruzan las dos rectas promedio de todo el video.
    m_izq, b_izq = np.mean(detectadas["izquierda"], axis=0)
    m_der, b_der = np.mean(detectadas["derecha"], axis=0)
    x_cruce = (b_der - b_izq) / (m_izq - m_der)
    y_cruce = m_izq * x_cruce + b_izq
    print(f"  Cruce de las dos rectas: x = {x_cruce:.0f}, y = {y_cruce:.0f} "
          f"(el lado de arriba de la región de interés está en y = {int(ROI_Y_ARRIBA * alto)})")
    print(f"  Video guardado en: {ruta_salida}")

    resultados[nombre] = {"alto": alto, "detectadas": detectadas, "dibujadas": dibujadas,
                          "mas_descartes": mas_descartes, "capturas": capturas}


# ======================================================================================
# 5. FILTRO DE PENDIENTE, PROMEDIO TEMPORAL Y RESULTADO
# Figuras y tablas que se arman con lo que se midió al procesar los videos completos.
# ======================================================================================

# --- Frame con más segmentos descartados por su pendiente -----------------------------
nombre = max(VIDEOS, key=lambda video: resultados[video]["mas_descartes"]["cantidad"])
caso = resultados[nombre]["mas_descartes"]
print(f"\n=== Filtro de pendiente: frame {caso['numero']} de {nombre}, con {caso['cantidad']} segmentos descartados ===")
print("  x1   y1   x2   y2  pendiente")
for segmento in sorted(caso["segmentos"]):
    if lado_del_segmento(segmento) == "descartado":
        x1, y1, x2, y2 = segmento
        print(f"{x1:4d} {y1:4d} {x2:4d} {y2:4d} {pendiente(segmento):10.2f}")

con_filtro = caso["frame"].copy()
dibujar_segmentos(con_filtro, caso["segmentos"])
sin_filtro = con_filtro.copy()
print("Pendiente de la recta promedio de ese frame:")
for lado in LADOS:
    # Sin el filtro, los segmentos se separan solo por el signo de la pendiente.
    rectas = []
    for segmento in caso["segmentos"]:
        m = pendiente(segmento)
        if (lado == "izquierda" and m < 0) or (lado == "derecha" and 0 < m < np.inf):
            rectas.append((m, segmento[1] - m * segmento[0]))
    recta_sin_filtro = np.mean(rectas, axis=0)
    recta_con_filtro = recta_promedio(caso["segmentos"], lado)
    print(f"  {lado}: {recta_sin_filtro[0]:.2f} sin el filtro, {recta_con_filtro[0]:.2f} con el filtro")
    dibujar_recta(sin_filtro, recta_sin_filtro, grosor=3)
    dibujar_recta(con_filtro, recta_con_filtro, grosor=3)

plt.figure(figsize=(14, 4.5))
plt.subplot(121)
mostrar_frame(sin_filtro, "Sin el filtro: los segmentos descartados (rojo) entran al promedio")
plt.subplot(122)
mostrar_frame(con_filtro, f"Con el filtro de pendiente: frame {caso['numero']} de {nombre}")
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "06_filtro_de_pendiente.png", dpi=120, bbox_inches="tight")
plt.show()

# --- Promedio temporal ----------------------------------------------------------------
print("\n=== Promedio temporal ===")
print("Movimiento medio entre frames, en px, del punto donde la recta corta el borde inferior:")
print("Video   Lado       " + "".join(f"{cantidad:4d} frames" for cantidad in PROMEDIOS_PRUEBA))
for nombre in VIDEOS:
    alto = resultados[nombre]["alto"]
    for lado in LADOS:
        detectadas = resultados[nombre]["detectadas"][lado]
        fila = f"{nombre:6s}  {lado:9s}  "
        for cantidad in PROMEDIOS_PRUEBA:
            # Recta que se dibujaría en cada frame si se promediara esa cantidad de frames.
            suaves = [promedio_ultimos(detectadas[:i + 1], cantidad) for i in range(len(detectadas))]
            fila += f"{salto_medio(suaves, alto):11.1f}"
        print(fila)

plt.figure(figsize=(14, 7))
panel = 1
for nombre in VIDEOS:
    alto = resultados[nombre]["alto"]
    for lado in LADOS:
        plt.subplot(2, 2, panel)
        x_detectadas = [x_en(recta, alto) for recta in resultados[nombre]["detectadas"][lado]]
        x_dibujadas = [x_en(recta, alto) for recta in resultados[nombre]["dibujadas"][lado]]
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

# --- Resultado: tres frames de cada video de salida -----------------------------------
plt.figure(figsize=(15, 6.8))
panel = 1
for nombre in VIDEOS:
    for numero, captura in resultados[nombre]["capturas"]:
        plt.subplot(2, 3, panel)
        mostrar_frame(captura, f"{nombre}, frame {numero}")
        panel += 1
plt.tight_layout()
plt.savefig(CARPETA_SALIDA / "08_resultado.png", dpi=120, bbox_inches="tight")
plt.show()

print(f"\nFiguras y videos guardados en: {CARPETA_SALIDA}")
