## Problema: Detección de carril

### Descripción del problema

Los videos `ruta_1.mp4` y `ruta_2.mp4` fueron grabados con una cámara fija en el interior de un auto, apuntando al frente, mientras el auto circula por una ruta. La consigna pide:

- **A)** Detectar el carril por el que circula el auto, mediante la detección de las dos líneas que lo delimitan.
- **B)** Generar y guardar cada video con las líneas del carril resaltadas en azul.

La solución está en `src/deteccion_carril.py`. Los dos videos tienen el mismo tamaño y la misma cantidad de frames por segundo:

```text
ruta_1: 960 x 540 píxeles, 25 frames por segundo, 221 frames (8.8 s)
ruta_2: 960 x 540 píxeles, 25 frames por segundo, 681 frames (27.2 s)
```

En `ruta_1`, la línea izquierda del carril es blanca y de trazos, y la derecha, blanca y continua. En `ruta_2`, la izquierda es amarilla y continua, y la derecha, blanca y de trazos. En los dos, la ruta es recta, así que cada línea del carril se modela con una recta $y = m \cdot x + b$, de pendiente $m$ y ordenada al origen $b$.

El script primero muestra cada paso con el primer frame de `ruta_1`, incluidos dos intentos que se descartaron, y después procesa los dos videos completos. En cada etapa imprime sus resultados, muestra la figura en pantalla y la guarda en `resultados/`. El informe sigue ese orden. El diagrama siguiente resume el método que quedó: los pasos que se aplican a cada frame, con qué función y para qué.

<!--raw-typst
#let paso(titulo, detalle) = box(stroke: 0.6pt, radius: 3pt, inset: (x: 6pt, y: 3pt), width: 100%)[#strong(titulo) · #text(size: 8pt, detalle)]
#let punta = polygon(fill: black, (0pt, 0pt), (6pt, 0pt), (3pt, 4.5pt))
#let flecha = block(width: 100%, height: 9pt)[#place(top + center, line(angle: 90deg, length: 5pt, stroke: 0.6pt)) #place(bottom + center, punta)]
#align(center, block(width: 94%, breakable: false)[
  #set par(justify: false, spacing: 2pt, leading: 0.45em)
  #set block(spacing: 2pt)
  #set text(size: 9pt)
  #set align(center)
  #show raw.where(block: false): it => text(font: ("Consolas", "DejaVu Sans Mono"), size: 7.5pt, it.text)
  #block(stroke: (paint: gray, dash: "dashed"), radius: 4pt, inset: 5pt, width: 100%)[
    #text(size: 8pt, fill: gray.darken(40%))[Para cada frame del video]
    #paso[Grises y suavizado][`cv2.cvtColor` y `cv2.GaussianBlur`: se trabaja con la intensidad y se atenúa el ruido]
    #flecha
    #paso[Bordes][`cv2.Canny`: marca los bordes de las líneas pintadas, blancas o amarillas]
    #flecha
    #paso[Región de interés][`cv2.fillPoly` y `cv2.bitwise_and`: deja solo los bordes del trapecio donde está el carril]
    #flecha
    #paso[Segmentos][`cv2.HoughLinesP`: une los píxeles de borde alineados en segmentos]
    #flecha
    #paso[Lado de cada segmento][`lado_del_segmento`: pendiente negativa, izquierda; positiva, derecha; casi horizontal, se descarta]
    #flecha
    #paso[Una recta por lado][`recta_promedio`: promedio de las pendientes y de las ordenadas de los segmentos del lado]
    #flecha
    #paso[Promedio temporal][`promedio_ultimos`: promedio de las rectas de los últimos 10 frames]
    #flecha
    #paso[Dibujo y grabación][`cv2.line` y `cv2.VideoWriter`: dibuja las dos rectas en azul y agrega el frame al video de salida]
  ]
  #text(size: 8pt)[Resultado: los dos lados del carril detectados en los 221 frames de un video y en los 681 del otro]
])
-->

La función `imshow` es la de la Unidad 3, con los mismos cambios que en el TP2: por defecto dibuja en la figura actual y sin barra de color, y muestra las imágenes de 8 bits con el rango completo. La lectura y la grabación de los videos siguen los dos scripts de ejemplo de la cátedra (`docs/ejemplo_leer_video.py` y `docs/ejemplo_grabar_video.py`).

### Bordes

Las líneas del carril son más claras que el asfalto, y lo que las define es el borde entre la pintura y el asfalto. Por eso el primer paso es detectar bordes (`bordes_canny`): el frame se pasa a grises, se suaviza con un filtro gaussiano de 5×5 para que el ruido no genere bordes, y se aplica Canny con `cv2.Canny(suavizada, 50, 150)`. Canny calcula el gradiente, lo afina con la supresión de no máximos y aplica un umbralado doble con histéresis: un píxel con gradiente mayor a 150 es borde; uno entre 50 y 150 es borde solo si está conectado a un píxel de borde; y uno menor a 50 se descarta.

No se usó el color. En grises, tanto la línea blanca como la amarilla son más claras que el asfalto, y Canny detecta sus bordes: en `ruta_2`, el lado de la línea amarilla se detecta en los 681 frames (sección 1.9).

```text
Píxeles de borde en todo el frame: 12714
```

Los umbrales se eligieron mirando el frame de detalle (Figura 1): cada línea pintada queda marcada por sus dos bordes, y el asfalto casi no tiene bordes. Fuera de la ruta hay muchos más: los árboles, el cartel, el alambrado, el guardarraíl, los autos y el horizonte.

![Primer frame de ruta_1, en grises, y bordes de Canny.](../resultados/01_bordes.png)

### Primer intento: Hough sobre todo el frame

Para pasar de píxeles de borde a rectas se usa la transformada de Hough. Cada recta se describe con dos parámetros, $\rho$ y $\theta$, y cada píxel de borde vota por todas las rectas que pasan por él. Las rectas con muchos votos son las que tienen muchos píxeles de borde alineados. La versión probabilística, `cv2.HoughLinesP`, es la de la ayuda de la consigna: en lugar de $\rho$ y $\theta$ devuelve los extremos $(x_1, y_1, x_2, y_2)$ de cada segmento que encuentra.

El primer intento fue aplicarla a los bordes del frame completo, y separar los segmentos en izquierda y derecha por su pendiente (sección 1.7):

```text
Primer intento, Hough sobre todo el frame: 146 segmentos
  izquierda: 25
  derecha: 16
  descartado: 105
```

Hay 146 segmentos, y la mayoría no son del carril (Figura 2): salen del cartel, del poste, del horizonte, del guardarraíl y de los árboles. Además, entre los 25 de la izquierda y los 16 de la derecha hay segmentos del cartel, del poste y de los árboles que tienen una pendiente parecida a la de una línea del carril. Al promediarlos con los del carril, las dos rectas (en azul) se cruzan en medio de la ruta y no siguen ninguna línea. Con la pendiente sola no alcanza para saber qué segmentos son del carril: hay que limitar dónde se busca.

![Hough sobre todos los bordes del frame: segmentos de pendiente negativa (verde), positiva (amarillo) y descartados (rojo), y la recta promedio de cada lado (azul).](../resultados/02_intento_sin_region.png)

### Región de interés

La cámara está fija en el auto, así que el carril aparece siempre en la misma zona del frame: abajo, entre los dos bordes inferiores, y se angosta hacia el centro, donde las dos líneas parecen juntarse. Arriba de esa zona están el cielo y el paisaje. Como propuso la cátedra en la clase del 17/11, la búsqueda se limita a una región de interés con forma de trapecio, que se define en fracciones del tamaño del frame: el lado de abajo va del 5 % al 95 % del ancho, sobre el borde inferior, y el de arriba, del 45 % al 55 % del ancho, al 60 % del alto.

```text
Vértices de la región de interés (x, y):
  (48, 540)
  (432, 324)
  (528, 324)
  (912, 540)
```

La máscara (`mascara_roi`) se arma con `cv2.fillPoly`, la segunda ayuda de la consigna: sobre una imagen negra del tamaño del frame se pinta de blanco el trapecio (Figura 3). Las dos líneas del carril quedan adentro, y afuera quedan el cielo, el paisaje, el guardarraíl y los otros carriles.

![Máscara de la región de interés y frame dentro de la región.](../resultados/03_region_de_interes.png)

El lado de arriba se puso al 60 % del alto para que quede un poco por debajo del punto donde se cruzan las dos líneas. Con los videos procesados se comprobó: las dos rectas se cruzan en $y = 305$ en `ruta_1` y en $y = 309$ en `ruta_2` (sección 1.9), y el lado de arriba está en $y = 324$.

### Segundo intento: la máscara antes de Canny

Faltaba decidir en qué momento aplicar la máscara. Lo primero que se probó fue enmascarar el frame y después buscar los bordes. No sirve: el frame enmascarado es negro fuera del trapecio, y el salto entre el asfalto y el negro es un borde más. Canny marca todo el contorno del trapecio (Figura 4, arriba) y Hough lo detecta como segmentos:

```text
Segundo intento, máscara antes de Canny: 18 segmentos
Máscara después de Canny: 13 segmentos
Punto donde la recta promedio corta el borde inferior del frame:
  izquierda: x = 109 con la máscara antes, x = 159 con la máscara después
  derecha: x = 877 con la máscara antes, x = 861 con la máscara después
```

Hay 5 segmentos más, y los nuevos siguen el contorno del trapecio (Figura 4, arriba a la derecha). Los dos lados inclinados del trapecio tienen pendiente $\pm 0{,}56$ (suben 216 píxeles en 384), parecida a la de las líneas del carril, así que entran al promedio y corren las rectas: 50 píxeles la izquierda y 16 la derecha en el borde inferior.

Por eso se hace al revés: Canny se aplica al frame completo, y la máscara, a la imagen de bordes, con `cv2.bitwise_and`. Así quedan solo los bordes que ya existían dentro del trapecio (Figura 4, abajo).

![Bordes y segmentos con la máscara aplicada antes de Canny (arriba) y después (abajo), en la mitad inferior del frame.](../resultados/04_mascara_antes_o_despues.png)

### Segmentos y umbral de Hough

`cv2.HoughLinesP` se aplica a los bordes de la región de interés (`segmentos_hough`) con estos parámetros:

- `rho = 1` y `theta = np.pi / 180`: la resolución con la que se prueban las rectas, de 1 píxel y de 1 grado.
- `threshold = 30`: los votos mínimos para aceptar un segmento.
- `minLineLength = 20`: los segmentos de menos de 20 píxeles se descartan.
- `maxLineGap = 100`: dos puntos alineados se unen en un mismo segmento si entre ellos hay un hueco de hasta 100 píxeles. Sirve para la línea de trazos, que tiene huecos entre un trazo y el siguiente.

En el frame de detalle encuentra 13 segmentos:

```text
  x1   y1   x2   y2  pendiente  lado
 187  512  358  388      -0.73  izquierda
 187  513  427  339      -0.72  izquierda
 187  514  449  324      -0.73  izquierda
 199  515  450  326      -0.75  izquierda
 202  514  453  325      -0.75  izquierda
 203  514  455  324      -0.75  izquierda
 507  324  739  469       0.62  derecha
 514  324  870  538       0.60  derecha
 514  327  671  425       0.62  derecha
 515  324  698  434       0.60  derecha
 516  326  869  539       0.60  derecha
 692  440  848  538       0.63  derecha
 727  463  847  538       0.62  derecha
```

Hay varios segmentos por línea, porque cada línea pintada tiene dos bordes y Hough puede partir un mismo borde en más de un segmento. Los de la izquierda muestran el efecto de `maxLineGap`: empiezan en el trazo más cercano, alrededor de $y = 514$, y cinco de los seis llegan hasta arriba de la región (entre $y = 324$ e $y = 339$), pasando por los huecos entre los trazos (Figura 4, abajo).

El parámetro que más cambia el resultado es el umbral de votos. Para elegirlo, el script recorre los dos videos completos con siete umbrales y cuenta en cuántos frames un lado se queda sin segmentos, cuántos segmentos hay por frame y cuántos se descartan por su pendiente (sección 1.7):

| Video | Umbral | Frames sin izquierda | Frames sin derecha | Segmentos por frame | Descartados |
|:--|--:|--:|--:|--:|--:|
| ruta_1 | 10 | 0 | 0 | 17,8 | 78 |
| ruta_1 | 20 | 0 | 0 | 12,9 | 8 |
| ruta_1 | 30 | 0 | 0 | 10,8 | 0 |
| ruta_1 | 40 | 0 | 0 | 9,2 | 0 |
| ruta_1 | 50 | 3 | 0 | 8,2 | 0 |
| ruta_1 | 60 | 20 | 0 | 7,2 | 0 |
| ruta_1 | 80 | 87 | 0 | 5,9 | 0 |
| ruta_2 | 10 | 0 | 0 | 20,1 | 1104 |
| ruta_2 | 20 | 0 | 0 | 14,2 | 278 |
| ruta_2 | 30 | 0 | 0 | 11,5 | 66 |
| ruta_2 | 40 | 0 | 0 | 9,9 | 36 |
| ruta_2 | 50 | 0 | 1 | 8,6 | 26 |
| ruta_2 | 60 | 0 | 30 | 7,6 | 13 |
| ruta_2 | 80 | 0 | 202 | 5,8 | 0 |

El lado que se pierde con un umbral alto es siempre el de la línea de trazos (la izquierda en `ruta_1` y la derecha en `ruta_2`): tiene menos píxeles de borde que la continua y junta menos votos. Con 50 ya falta en algunos frames, y con 80, en 87 de los 221 frames de `ruta_1` y en 202 de los 681 de `ruta_2`. Con un umbral bajo pasa lo contrario: no falta ningún lado, pero se aceptan segmentos con pocos votos que no son del carril, y los descartados por su pendiente suben a 78 y a 1104 con umbral 10. Los umbrales de 10 a 40 detectan los dos lados en todos los frames de los dos videos. Entre ellos se eligió 30: con 10 y con 20 pasan más segmentos que no son del carril, y 40 es el último antes de que empiecen a faltar frames, así que 30 deja un margen.

### Una recta por lado

La consigna pide las dos líneas que delimitan el carril, y la cátedra aclaró en la presentación del TP que hay que dibujar una única recta por lado, no todos los segmentos. Para eso hay que separar los segmentos por lado y resumir cada grupo en una recta.

Los segmentos se separan por el signo de su pendiente (`lado_del_segmento`). En la imagen, la coordenada $y$ crece hacia abajo. La línea izquierda del carril sube hacia la derecha, así que su pendiente es negativa, y la de la derecha baja hacia la derecha, con pendiente positiva. En la tabla de la sección anterior, los seis segmentos de pendiente negativa (de −0,75 a −0,72) son de la línea izquierda, y los siete de pendiente positiva (de 0,60 a 0,63), de la derecha.

La recta de cada lado (`recta_promedio`) es el promedio de sus segmentos: de cada segmento se calculan la pendiente y la ordenada al origen ($b = y_1 - m \cdot x_1$), y se promedian las pendientes por un lado y las ordenadas por el otro.

```text
Recta de cada lado (promedio de sus segmentos):
  izquierda: pendiente -0.739, ordenada al origen 657.3; pasa por x = 159 en el borde inferior
  derecha: pendiente 0.615, ordenada al origen 10.2; pasa por x = 861 en el borde inferior
```

Cada recta se dibuja desde el borde inferior del frame hasta el lado de arriba de la región de interés (Figura 5).

![Segmentos de cada lado en el frame de detalle y recta promedio de cada lado.](../resultados/05_segmentos_y_rectas.png)

Separar solo por el signo no alcanzó. Al procesar los videos completos, en algunos frames de `ruta_2` la recta de un lado se torcía. El script guarda el frame con más segmentos descartados, que es el 291 de `ruta_2`:

```text
=== Filtro de pendiente: frame 291 de ruta_2, con 5 segmentos descartados ===
  x1   y1   x2   y2  pendiente
  65  531  245  537       0.03
  65  534  156  531      -0.03
  70  530  245  536       0.03
  74  528  158  528       0.00
 133  537  245  538       0.01
Pendiente de la recta promedio de ese frame:
  izquierda: -0.65 sin el filtro, -0.72 con el filtro
  derecha: 0.35 sin el filtro, 0.59 con el filtro
```

Son los bordes de una marca blanca pintada sobre el asfalto, al pie del frame y a la izquierda de la línea amarilla (Figura 6). Los segmentos son casi horizontales, pero tres tienen pendiente apenas positiva y uno, apenas negativa. Sin un filtro, cuentan como segmentos del lado derecho y del izquierdo: la pendiente promedio del derecho baja de 0,59 a 0,35 y su recta cruza todo el carril, y la del izquierdo pasa de −0,72 a −0,65.

Por eso se agregó un filtro: un segmento se usa solo si el valor absoluto de su pendiente está entre 0,4 y 2. El mínimo queda por debajo de las pendientes de las líneas del carril, que en los dos videos van de 0,54 a 0,83 en valor absoluto (sección 1.9), y lejos de las de estos segmentos, que no pasan de 0,03. El máximo deja afuera los segmentos casi verticales y los verticales, que no tienen pendiente. En `ruta_1` el filtro no descarta ningún segmento, y en `ruta_2`, 66.

![Frame 291 de ruta_2: recta promedio de cada lado (azul) sin el filtro de pendiente y con el filtro. En rojo, los segmentos descartados.](../resultados/06_filtro_de_pendiente.png)

### Promedio temporal

Con lo anterior hay una recta por lado en cada frame, pero cada una sale de los segmentos de ese frame, y de un frame al siguiente los segmentos cambian un poco: la recta tiembla. Para medirlo se usa el punto donde la recta corta el borde inferior del frame, y cuánto se mueve ese punto, en promedio, entre un frame y el siguiente. Sin promediar, se mueve entre 2,6 y 4,7 píxeles por frame (primera columna de la tabla de abajo).

La cátedra propuso en la presentación del TP suavizar las rectas en el tiempo: guardar la pendiente y la ordenada de los últimos frames y mostrar su promedio. Es lo que hace el script: guarda en una lista la recta de cada frame, y la que dibuja es el promedio de las últimas 10 (`promedio_ultimos`). En los primeros frames de cada video promedia las que hay. Si en un frame un lado no tiene segmentos, no se agrega nada a la lista y se dibuja el promedio de las rectas anteriores.

Para elegir la cantidad de frames, el script calcula el mismo movimiento medio con promedios de 1, 5, 10 y 25 frames (1 frame es no promediar):

| Video | Lado | 1 frame | 5 frames | 10 frames | 25 frames |
|:--|:--|--:|--:|--:|--:|
| ruta_1 | izquierda | 3,8 | 1,1 | 0,7 | 0,5 |
| ruta_1 | derecha | 2,6 | 1,0 | 0,7 | 0,5 |
| ruta_2 | izquierda | 2,9 | 0,9 | 0,6 | 0,4 |
| ruta_2 | derecha | 4,7 | 1,3 | 0,8 | 0,5 |

Con 5 frames el movimiento baja a alrededor de 1 píxel, y con 10, a menos de 1. De 10 a 25 baja 0,3 píxeles como mucho, y a cambio la recta dibujada pasa a depender de lo que pasó durante el último segundo, así que tarda más en seguir un cambio real de la posición del auto en el carril. Se eligieron 10 frames, que a 25 frames por segundo son 0,4 segundos.

La Figura 7 muestra ese punto a lo largo de cada video. La curva gris, la recta de cada frame, tiene saltos de un frame al siguiente. La azul, el promedio de 10 frames, sigue los cambios lentos, que son los del auto moviéndose dentro del carril, sin esos saltos.

![Punto donde la recta corta el borde inferior del frame, en cada frame: recta del frame (gris) y promedio de los últimos 10 frames (azul).](../resultados/07_promedio_temporal.png)

### Videos de salida (ítems A y B)

El script procesa cada video frame a frame, con el esquema del ejemplo de la cátedra. Para cada frame aplica los pasos anteriores, dibuja las dos rectas en azul con `cv2.line`, muestra el frame en una ventana con `cv2.imshow` y lo agrega al video de salida con `cv2.VideoWriter`, que tiene el mismo tamaño y los mismos frames por segundo que el de entrada. Al terminar cada video imprime un resumen:

```text
ruta_1: 221 frames procesados
  izquierda: sin detectar en 0 frames; pendiente de -0.83 a -0.64
    movimiento medio entre frames en el borde inferior: 3.8 px sin promediar, 0.7 px con el promedio de 10 frames
  derecha: sin detectar en 0 frames; pendiente de 0.56 a 0.71
    movimiento medio entre frames en el borde inferior: 2.6 px sin promediar, 0.7 px con el promedio de 10 frames
  Segmentos descartados por su pendiente: 0
  Cruce de las dos rectas: x = 481, y = 305 (el lado de arriba de la región de interés está en y = 324)
  Video guardado en: resultados\ruta_1_carril.mp4

ruta_2: 681 frames procesados
  izquierda: sin detectar en 0 frames; pendiente de -0.83 a -0.62
    movimiento medio entre frames en el borde inferior: 2.9 px sin promediar, 0.6 px con el promedio de 10 frames
  derecha: sin detectar en 0 frames; pendiente de 0.54 a 0.70
    movimiento medio entre frames en el borde inferior: 4.7 px sin promediar, 0.8 px con el promedio de 10 frames
  Segmentos descartados por su pendiente: 66
  Cruce de las dos rectas: x = 479, y = 309 (el lado de arriba de la región de interés está en y = 324)
  Video guardado en: resultados\ruta_2_carril.mp4
```

Los dos lados del carril se detectan en todos los frames de los dos videos (ítem A): 221 en `ruta_1` y 681 en `ruta_2`. Las pendientes de cada lado se mantienen en un rango angosto durante todo el video, lo que indica que la recta de cada frame sale siempre de la misma línea de la ruta. Los videos con las rectas en azul (ítem B) quedan en `resultados/ruta_1_carril.mp4` y `resultados/ruta_2_carril.mp4`. La Figura 8 muestra tres frames de cada uno: las rectas quedan sobre las líneas del carril, tanto en las continuas como en las de trazos, y en la amarilla igual que en las blancas.

![Tres frames de cada video de salida, con las dos rectas del carril en azul.](../resultados/08_resultado.png)

### Dificultades y conclusiones

La principal dificultad fue quedarse solo con los segmentos del carril. Hough sobre el frame completo da 146 segmentos en un solo frame, casi todos del paisaje. La región de interés los reduce a 13, siempre que la máscara se aplique a los bordes y no al frame: aplicada antes de Canny, el contorno del trapecio se detecta como si fueran líneas del carril. Dentro de la región todavía aparecen segmentos que no son del carril, como los de una marca pintada en el asfalto, y se descartan por su pendiente.

La segunda dificultad fue la línea de trazos, que tiene menos píxeles de borde que la continua. Es el lado que se pierde cuando el umbral de votos de Hough es alto, y por eso el umbral se eligió contando los frames sin detección en los dos videos completos. El parámetro `maxLineGap` ayuda a unir los trazos en segmentos largos.

La tercera es propia de trabajar con video: una detección correcta en cada frame no alcanza si la recta tiembla de un frame al siguiente. El promedio de los últimos 10 frames baja ese movimiento de entre 2,6 y 4,7 píxeles por frame a menos de 1.

El método tiene límites. La región de interés es fija y supone que la cámara no cambia de posición y que el auto va por el centro de un carril: en un cambio de carril, las líneas saldrían del trapecio. Cada línea se modela con una recta, así que no sirve para curvas. La recta de cada lado es un promedio, y un promedio no distingue un segmento equivocado de uno bueno: si un auto se metiera en la región de interés con bordes de pendiente parecida a la del carril, correría la recta. Y los umbrales de Canny y de Hough se ajustaron para estos dos videos, de día y con el asfalto oscuro: con otra iluminación habría que revisarlos.
