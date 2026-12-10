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

El script tiene tres partes. La primera define los parámetros y las funciones. La segunda muestra cada paso con el primer frame de `ruta_1`, incluidos dos intentos que se descartaron, y después recorre los dos videos completos para elegir los parámetros. La tercera resuelve los ítems A y B: procesa los dos videos, los muestra y los graba. En cada etapa imprime sus resultados, muestra la figura en pantalla y la guarda en `resultados/`. El informe sigue ese orden. El diagrama siguiente resume el método que quedó: los pasos que se aplican a cada frame, con qué función y para qué.

<!--raw-typst
#let paso(titulo, detalle) = box(stroke: 0.6pt, radius: 3pt, inset: (x: 6pt, y: 2pt), width: 100%)[#strong(titulo) · #text(size: 8pt, detalle)]
#let punta = polygon(fill: black, (0pt, 0pt), (6pt, 0pt), (3pt, 4.5pt))
#let flecha = block(width: 100%, height: 7pt)[#place(top + center, line(angle: 90deg, length: 3pt, stroke: 0.6pt)) #place(bottom + center, punta)]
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
    #paso[Lado de cada segmento][`lado_del_segmento`: según la pendiente, izquierda, derecha o descartado]
    #flecha
    #paso[Una recta por lado][`recta_promedio`: promedio de las pendientes y de las ordenadas de los segmentos]
    #flecha
    #paso[Promedio temporal][`promedio_ultimos`: promedio de las rectas de los últimos 10 frames]
    #flecha
    #paso[Dibujo y grabación][`cv2.line`, `cv2.addWeighted` y `cv2.VideoWriter`: dibuja las rectas y graba el frame]
  ]
  #text(size: 8pt)[Resultado: una recta de cada lado en los 221 frames de un video y en los 681 del otro]
])
-->

La función `imshow` es la de la Unidad 3, adaptada: por defecto dibuja en la figura actual y sin barra de color, y muestra las imágenes de 8 bits con el rango completo. La lectura y la grabación de los videos siguen los dos scripts de ejemplo de la cátedra (`docs/ejemplo_leer_video.py` y `docs/ejemplo_grabar_video.py`).

### Bordes

Las líneas del carril son más claras que el asfalto, y lo que las define es el borde entre la pintura y el asfalto. Por eso el primer paso es detectar bordes (`bordes_canny`): el frame se pasa a grises, se suaviza con un filtro gaussiano de 5×5 para que el ruido no genere bordes, y se aplica Canny con `cv2.Canny(suavizada, 50, 150)`. Canny calcula el gradiente, lo afina con la supresión de no máximos y aplica un umbralado doble con histéresis: un píxel con gradiente mayor a 150 es borde; uno entre 50 y 150 es borde solo si está conectado a uno mayor a 150, directamente o a través de otros píxeles entre 50 y 150; y uno menor a 50 se descarta.

No se usó el color. En grises, tanto la línea blanca como la amarilla son más claras que el asfalto, y Canny detecta sus bordes: en `ruta_2`, el lado de la línea amarilla tiene recta en los 681 frames, y la recta queda sobre la línea (sección 1.11).

El tamaño del filtro y los umbrales se eligieron mirando el frame de detalle (Figura 1): cada línea pintada queda marcada por sus dos bordes, y el asfalto casi no tiene bordes. Fuera de la ruta hay muchos más: los árboles, el cartel, el alambrado, el guardarraíl, los autos y el horizonte.

![Primer frame de ruta_1 y sus bordes de Canny.](../resultados/01_bordes.png)

### Primer intento: Hough sobre todo el frame

Para pasar de píxeles de borde a rectas se usa la transformada de Hough. Cada recta se describe con dos parámetros, $\rho$ y $\theta$, y cada píxel de borde vota por todas las rectas que pasan por él. Las rectas con muchos votos son las que tienen muchos píxeles de borde alineados. La versión probabilística, `cv2.HoughLinesP`, es la de la ayuda de la consigna. En lugar de hacer votar a todos los píxeles de borde, los toma en orden aleatorio, y cuando una recta junta los votos del umbral, recorre los píxeles de borde que están sobre ella. Por eso, en lugar de $\rho$ y $\theta$, devuelve los extremos $(x_1, y_1, x_2, y_2)$ de cada segmento que encuentra.

El primer intento fue aplicarla a los bordes del frame completo y separar los segmentos por el signo de su pendiente: negativa, izquierda; positiva, derecha. Los segmentos casi horizontales y casi verticales se descartan, con un filtro de pendiente que se explica en la sección 1.8.

```text
Primer intento, Hough sobre todo el frame: 146 segmentos
  izquierda: 25
  derecha: 16
  descartado: 105
```

Hay 146 segmentos, y la mayoría no son del carril (Figura 2): salen del cartel, del poste, del horizonte, del guardarraíl y de los árboles. Además, entre los 25 de la izquierda y los 16 de la derecha hay segmentos del cartel, del poste y de los árboles que tienen una pendiente parecida a la de una línea del carril. Al promediarlos con los del carril, las dos rectas (en azul) se cruzan en medio de la ruta y no siguen ninguna línea. Con la pendiente sola no alcanza para saber qué segmentos son del carril: hay que limitar dónde se busca.

![Hough sobre todos los bordes del frame: segmentos de pendiente negativa (verde), positiva (amarillo) y descartados (rojo), y la recta promedio de cada lado (azul).](../resultados/02_intento_sin_region.png)

### Región de interés

La cámara está fija en el auto, así que el carril aparece siempre en la misma zona del frame: abajo, entre los dos bordes inferiores, y se angosta hacia el centro, donde las dos líneas parecen juntarse. Arriba de esa zona están el cielo y el paisaje. Por eso la búsqueda se limita a una región de interés con forma de trapecio, que se define en fracciones del tamaño del frame: el lado de abajo va del 5 % al 95 % del ancho, sobre el borde inferior, y el de arriba, del 45 % al 55 % del ancho, al 60 % del alto.

```text
Vértices de la región de interés (x, y):
  (48, 540)
  (432, 324)
  (528, 324)
  (912, 540)
Píxeles de borde: 12714 en todo el frame, 1696 dentro de la región de interés
```

La máscara (`mascara_roi`) se arma con `cv2.fillPoly`, la segunda ayuda de la consigna: sobre una imagen negra del tamaño del frame se pinta de blanco el trapecio (Figura 3). Las dos líneas del carril quedan adentro, y afuera quedan el cielo, el paisaje, el guardarraíl y los otros carriles. Dentro de la región queda el 13 % de los píxeles de borde del frame.

![Máscara de la región de interés y frame dentro de la región.](../resultados/03_region_de_interes.png)

El lado de arriba se puso al 60 % del alto para que quede un poco por debajo del punto donde se cruzan las dos líneas, y los extremos de los dos lados, para que las líneas queden adentro aunque el auto se corra un poco dentro del carril. Con los dos videos completos se comprueba que las dos líneas quedan adentro en todos los frames (sección 1.7).

### Segundo intento: la máscara antes de Canny

Faltaba decidir en qué momento aplicar la máscara. Lo primero que se probó fue enmascarar el frame y después buscar los bordes. No sirve: el frame enmascarado es negro fuera del trapecio, y el salto entre el asfalto y el negro es un borde más. Canny marca los dos lados inclinados y el de arriba del trapecio (el de abajo cae sobre el borde del frame), como se ve en la Figura 4, arriba, y Hough los detecta como segmentos:

```text
Segundo intento, máscara antes de Canny: 18 segmentos
Máscara después de Canny: 13 segmentos
Punto donde la recta promedio corta el borde inferior del frame:
  izquierda: x = 109 con la máscara antes, x = 159 con la máscara después
  derecha: x = 877 con la máscara antes, x = 861 con la máscara después
```

Con la máscara antes de Canny aparecen 18 segmentos en lugar de 13, y varios siguen el contorno del trapecio (Figura 4, arriba a la derecha). Los dos lados inclinados del trapecio tienen pendiente ±0,56 (suben 216 píxeles en 384), parecida a la de las líneas del carril, así que entran al promedio y corren las rectas: 50 píxeles la izquierda y 16 la derecha en el borde inferior.

Por eso se hace al revés: Canny se aplica al frame completo, y la máscara, a la imagen de bordes, con `cv2.bitwise_and` (`bordes_en_roi`). Así quedan solo los bordes que ya existían dentro del trapecio (Figura 4, abajo).

![Bordes y segmentos con la máscara aplicada antes de Canny (arriba) y después (abajo), en la mitad inferior del frame.](../resultados/04_mascara_antes_o_despues.png)

### Segmentos

`cv2.HoughLinesP` se aplica a los bordes de la región de interés (`segmentos_hough`) con estos parámetros:

- `rho = 1` y `theta = np.pi / 180`: la resolución con la que se prueban las rectas, de 1 píxel y de 1 grado.
- `threshold = 30`: los votos mínimos para aceptar un segmento. Se elige en la sección 1.9.
- `minLineLength = 20`: los segmentos de menos de 20 píxeles se descartan.
- `maxLineGap = 100`: dos puntos alineados se unen en un mismo segmento si entre ellos hay un hueco de hasta 100 píxeles. Con un valor alto, los segmentos de la línea de trazos pasan por encima de los huecos entre un trazo y el siguiente, y quedan más largos.

Los dos últimos, como el filtro y los umbrales de Canny, se fijaron mirando el frame de detalle. En ese frame, Hough encuentra 13 segmentos:

```text
Segmentos en la región de interés: 6 a la izquierda, 7 a la derecha y 0 descartados
```

```text
Segmentos de la izquierda:
  x1   y1   x2   y2  pendiente
 187  512  358  388      -0.73
 187  513  427  339      -0.72
 187  514  449  324      -0.73
 199  515  450  326      -0.75
 202  514  453  325      -0.75
 203  514  455  324      -0.75
```

```text
Segmentos de la derecha:
  x1   y1   x2   y2  pendiente
 507  324  739  469       0.62
 514  324  870  538       0.60
 514  327  671  425       0.62
 515  324  698  434       0.60
 516  326  869  539       0.60
 692  440  848  538       0.63
 727  463  847  538       0.62
```

Hay varios segmentos por línea, porque cada línea pintada tiene dos bordes y Hough puede partir un mismo borde en más de un segmento. Los de la izquierda muestran el efecto de `maxLineGap`: empiezan en el trazo más cercano, alrededor de $y = 514$, y cinco de los seis llegan hasta arriba de la región (entre $y = 324$ e $y = 339$), pasando por los huecos entre los trazos (Figura 4, abajo).

### Una recta por lado

La consigna pide detectar las dos líneas que delimitan el carril, y en su Figura 2 se ve una sola recta por línea, no todos los segmentos. Para eso hay que separar los segmentos por lado y resumir cada grupo en una recta.

Los segmentos se separan por el signo de su pendiente (`lado_del_segmento`). En la imagen, la coordenada $y$ crece hacia abajo. La línea izquierda del carril sube hacia la derecha, así que su pendiente es negativa, y la de la derecha baja hacia la derecha, con pendiente positiva. En las tablas de la sección anterior, los seis segmentos de pendiente negativa (de −0,75 a −0,72) son de la línea izquierda, y los siete de pendiente positiva (de 0,60 a 0,63), de la derecha.

La recta de cada lado (`recta_promedio`) es el promedio de sus segmentos: de cada segmento se calculan la pendiente y la ordenada al origen ($b = y_1 - m \cdot x_1$), y se promedian las pendientes por un lado y las ordenadas por el otro.

```text
Recta de cada lado (promedio de sus segmentos):
  izquierda: pendiente -0.739 y ordenada 657.3; x = 159 en el borde inferior
  derecha: pendiente 0.615 y ordenada 10.2; x = 861 en el borde inferior
```

Cada recta se dibuja desde el borde inferior del frame hasta el lado de arriba de la región de interés (Figura 5), de la forma que se explica en la sección 1.11.

![Segmentos de cada lado en el frame de detalle, izquierda en verde y derecha en amarillo, y recta de cada lado.](../resultados/05_segmentos_y_rectas.png)

Para ver si esto sirve en todos los frames, el script recorre los dos videos completos con el umbral de Hough que se elige en la sección 1.9 y guarda la recta de cada lado en cada frame:

```text
=== Rectas de cada frame con el umbral elegido (30) ===
ruta_1: recta izquierda en 221 de 221 frames, derecha en 221
  izquierda: x en el borde inferior de 118 a 191
  derecha: x en el borde inferior de 816 a 900
  cruce de las rectas: x = 481, y = 305 (lado de arriba de la región: y = 324)
ruta_2: recta izquierda en 681 de 681 frames, derecha en 681
  izquierda: x en el borde inferior de 112 a 201
  derecha: x en el borde inferior de 824 a 903
  cruce de las rectas: x = 479, y = 309 (lado de arriba de la región: y = 324)
```

Hay una recta de cada lado en todos los frames de los dos videos. El resumen comprueba además la región de interés. Las rectas promedio de cada video se cruzan un poco por encima del lado de arriba de la región, y en el medio de ese lado, que va de $x = 432$ a $x = 528$. En el borde inferior, las rectas caen entre $x = 112$ y $x = 201$ a la izquierda, y entre $x = 816$ y $x = 903$ a la derecha: siempre dentro del lado de abajo, que va de $x = 48$ a $x = 912$, aunque a la derecha, en `ruta_2`, el margen es de solo 9 píxeles.

### Filtro de pendiente

Separar los segmentos solo por el signo de su pendiente no alcanza. Para verlo, el script busca, entre los frames de los dos videos, el que tiene más segmentos descartados por el filtro de pendiente que se describe más abajo. Es el 291 de `ruta_2`:

```text
=== Filtro de pendiente: frame 291 de ruta_2, con 5 segmentos descartados ===
  x1   y1   x2   y2  pendiente
  65  531  245  537       0.03
  65  534  156  531      -0.03
  70  530  245  536       0.03
  74  528  158  528       0.00
 133  537  245  538       0.01
```

Son los bordes de una marca blanca pintada sobre el asfalto, al pie del frame, que pasa por debajo de la línea amarilla (Figura 6). Los segmentos son casi horizontales: tres tienen pendiente apenas positiva, uno apenas negativa y uno, cero. El de pendiente cero se descarta siempre, porque no tiene signo. Sin el filtro, los tres de pendiente positiva cuentan como segmentos del lado derecho, aunque están a la izquierda de la imagen, y el de pendiente negativa, del izquierdo:

```text
Pendiente de la recta de cada lado en ese frame:
  izquierda: -0.65 sin el filtro, -0.72 con el filtro
  derecha: 0.35 sin el filtro, 0.59 con el filtro
```

Con el filtro, las dos rectas siguen las líneas pintadas. Sin el filtro, cambian las dos, y la derecha queda tan inclinada que cruza todo el carril.

![Frame 291 de ruta_2: recta promedio de cada lado (azul) sin el filtro de pendiente y con el filtro. En verde y amarillo, los segmentos de cada lado; en rojo, los descartados.](../resultados/06_filtro_de_pendiente.png)

Por eso un segmento entra al promedio solo si el valor absoluto de su pendiente está entre 0,43 y 2. Para fijar los límites, el script junta las pendientes de todos los segmentos de los dos videos, con el umbral elegido:

```text
Pendiente de los segmentos de los dos videos, en valor absoluto:
  aceptados: 10175, el de menor pendiente con 0.46
  descartados por ser mayores a 2.0: 0
  descartados por ser menores a 0.43: 67, el de mayor pendiente con 0.40
  ese segmento: (392, 346, 447, 324), frame 607 de ruta_2
```

Entre el descartado de mayor pendiente (0,40) y el aceptado de menor pendiente (0,46) no hay ningún segmento, y el mínimo se puso en el medio, en 0,43. Ese descartado no es una marca horizontal como las del frame 291: es un segmento corto en la esquina de arriba a la izquierda de la región, cuyo vértice está en $(432, 324)$, sobre el borde del asfalto, donde empieza la banquina. El máximo deja afuera los segmentos casi verticales, que pesarían mucho en el promedio de las pendientes. En la región de interés de estos videos no aparece ninguno, pero sí sobre el frame completo: en la Figura 2 (sección 1.3) se ven en rojo los del poste del cartel y los de los árboles de la izquierda. Con el umbral elegido, el filtro descarta 67 segmentos en `ruta_2` y ninguno en `ruta_1` (tabla de la sección 1.9).

### Umbral de Hough

El umbral de votos se eligió con los dos videos completos. El criterio: tiene que dejar una recta de cada lado en todos los frames de los dos videos, y entre los que lo cumplen conviene uno alto, que acepta menos segmentos que no son del carril, pero sin quedar en el límite a partir del cual empiezan a faltar lados. El script recorre los dos videos completos con siete umbrales y cuenta en cuántos frames un lado se queda sin recta, cuántos segmentos hay por frame y cuántos se descartan por su pendiente:

| Video | Umbral | Frames sin izquierda | Frames sin derecha | Segmentos por frame | Descartados |
|:--|--:|--:|--:|--:|--:|
| ruta_1 | 10 | 0 | 0 | 17,8 | 81 |
| ruta_1 | 20 | 0 | 0 | 12,9 | 8 |
| ruta_1 | 30 | 0 | 0 | 10,8 | 0 |
| ruta_1 | 40 | 0 | 0 | 9,2 | 0 |
| ruta_1 | 50 | 3 | 0 | 8,2 | 0 |
| ruta_1 | 60 | 20 | 0 | 7,2 | 0 |
| ruta_1 | 80 | 87 | 0 | 5,9 | 0 |
| ruta_2 | 10 | 0 | 0 | 20,1 | 1139 |
| ruta_2 | 20 | 0 | 0 | 14,2 | 291 |
| ruta_2 | 30 | 0 | 0 | 11,5 | 67 |
| ruta_2 | 40 | 0 | 0 | 9,9 | 36 |
| ruta_2 | 50 | 0 | 1 | 8,6 | 26 |
| ruta_2 | 60 | 0 | 30 | 7,6 | 13 |
| ruta_2 | 80 | 0 | 202 | 5,8 | 0 |

El lado que se pierde con un umbral alto es siempre el de la línea de trazos (la izquierda en `ruta_1` y la derecha en `ruta_2`): tiene menos píxeles de borde que la continua y junta menos votos. Con 50 ya falta en algunos frames, y con 80, en 87 de los 221 frames de `ruta_1` y en 202 de los 681 de `ruta_2`. Con un umbral bajo pasa lo contrario: no falta ningún lado, pero se aceptan segmentos con pocos votos que no son del carril. Se ve en las dos últimas columnas: con umbral 10 hay más segmentos por frame que con 30 (17,8 contra 10,8 en `ruta_1`), y los descartados llegan a 81 y a 1139. Los umbrales de 10 a 40 dejan los dos lados en todos los frames. El más alto es 40, pero está en el límite: con el siguiente, 50, ya faltan lados en 3 frames de `ruta_1` y en 1 de `ruta_2`. Por eso se eligió 30, un escalón más abajo.

### Promedio temporal

Con lo anterior hay una recta por lado en cada frame, pero cada una sale de los segmentos de ese frame, y de un frame al siguiente los segmentos cambian un poco: la recta tiembla. Para medirlo se usa el punto donde la recta corta el borde inferior del frame, y cuánto se mueve ese punto, en promedio, entre un frame y el siguiente. Sin promediar, se mueve entre 2,6 y 4,7 píxeles por frame (primera columna de la tabla de abajo).

Para suavizarla, el script guarda en una lista la pendiente y la ordenada de la recta de cada frame, y la recta que dibuja es el promedio de las últimas 10 (`promedio_ultimos`). En los primeros frames de cada video promedia las que hay. Si en un frame un lado no tuviera segmentos, no se agregaría nada a la lista y se dibujaría el promedio de las rectas anteriores; con el umbral elegido no pasa en ningún frame (sección 1.7).

Promediar tiene un costo: la recta dibujada se atrasa. Si la línea se mueve de forma pareja, el promedio de las últimas $N$ rectas coincide con la recta del medio, la de $(N - 1)/2$ frames antes. Para elegir la cantidad de frames, el script calcula el movimiento medio promediando 1, 5, 10 y 25 frames (1 es no promediar), que son las columnas de la tabla, y, en la última fila, ese atraso:

| Video | Lado | 1 | 5 | 10 | 25 |
|:--|:--|--:|--:|--:|--:|
| ruta_1 | izquierda | 3,8 | 1,1 | 0,7 | 0,5 |
| ruta_1 | derecha | 2,6 | 1,0 | 0,7 | 0,5 |
| ruta_2 | izquierda | 2,8 | 0,9 | 0,6 | 0,4 |
| ruta_2 | derecha | 4,7 | 1,3 | 0,8 | 0,5 |
| Atraso, en frames | | 0,0 | 2,0 | 4,5 | 12,0 |

Con 5 frames el movimiento baja a alrededor de 1 píxel, y con 10, a menos de 1. De 10 a 25 baja 0,3 píxeles como mucho, pero el atraso pasa de 4,5 frames (0,18 s a 25 frames por segundo) a 12 (0,48 s): la recta tardaría casi medio segundo en seguir al auto cuando se corre dentro del carril. Se eligieron 10 frames.

La Figura 7 muestra ese punto a lo largo de cada video. La curva gris, la recta de cada frame, tiene saltos de un frame al siguiente. La azul, el promedio de 10 frames, sigue los cambios lentos sin esos saltos. Esos cambios lentos son del auto corriéndose dentro del carril: en cada video, las curvas de la izquierda y de la derecha suben y bajan juntas, que es lo que pasa cuando el auto se corre hacia un costado y las dos líneas se corren hacia el otro en la imagen. También se ve el atraso: donde el punto se mueve más rápido, como entre los frames 180 y 200 de `ruta_1`, a la derecha, la curva azul queda por debajo de la gris.

![Punto donde la recta corta el borde inferior del frame, en cada frame: recta del frame (gris) y promedio de los últimos 10 frames (azul).](../resultados/07_promedio_temporal.png)

### Videos de salida (ítems A y B)

La tercera parte del script procesa cada video frame a frame, con el esquema del ejemplo de la cátedra. Para cada frame aplica los pasos anteriores, dibuja las dos rectas, muestra el frame en una ventana con `cv2.imshow` y lo agrega al video de salida con `cv2.VideoWriter`, que tiene el mismo tamaño y los mismos frames por segundo que el de entrada.

Las rectas se dibujan como en la Figura 2 de la consigna: en azul, pero dejando ver la pintura de la ruta (`dibujar_carril`). Cada recta se dibuja con `cv2.line`, de 10 píxeles de grosor, sobre una imagen negra del tamaño del frame, y esa capa se suma al frame con `cv2.addWeighted(frame, 1, capa, 1, 0)`. Donde la capa es negra, el frame queda igual. Donde hay recta, el canal azul llega a 255 y los otros dos quedan como estaban: sobre el asfalto se ve azul; sobre la pintura blanca, casi blanco, y sobre la amarilla, rosado claro. Así se ve si la recta queda sobre la línea pintada.

Al terminar cada video, el script imprime un resumen:

```text
=== Videos con el carril (ítems A y B) ===
ruta_1: 221 frames procesados, con recta izquierda en 221 y derecha en 221
  video guardado en: resultados\ruta_1_carril.mp4
ruta_2: 681 frames procesados, con recta izquierda en 681 y derecha en 681
  video guardado en: resultados\ruta_2_carril.mp4
```

En todos los frames de los dos videos hay una recta de cada lado (ítem A). Que haya una recta no asegura que esté bien ubicada, y eso se comprobó mirando los videos de salida: en los dos, las rectas siguen las líneas del carril durante todo el recorrido, tanto en las continuas como en las de trazos, y en la amarilla igual que en las blancas. Cuando el auto se corre más rápido dentro del carril, como alrededor del frame 190 de `ruta_1`, la recta queda corrida hacia el borde de la pintura: es el atraso del promedio que se ve en la Figura 7. La Figura 8 muestra tres frames de cada video. Los videos con las rectas en azul (ítem B) quedan en `resultados/ruta_1_carril.mp4` y `resultados/ruta_2_carril.mp4`.

![Tres frames de cada video de salida, con las dos rectas del carril en azul.](../resultados/08_resultado.png)

### Dificultades y conclusiones

El método encuentra las dos líneas del carril en todos los frames de los dos videos y genera los dos videos con las rectas en azul.

La principal dificultad fue quedarse solo con los segmentos del carril. Hough sobre el frame completo da 146 segmentos en un solo frame, la mayoría del paisaje. La región de interés los reduce a 13, siempre que la máscara se aplique a los bordes y no al frame: aplicada antes de Canny, el contorno del trapecio se detecta como si fueran líneas del carril. Dentro de la región todavía aparecen segmentos que no son del carril, como los de una marca pintada en el asfalto o los del borde del asfalto, y se descartan por su pendiente.

La segunda dificultad fue la línea de trazos, que tiene menos píxeles de borde que la continua. Es el lado que se pierde cuando el umbral de votos de Hough es alto, y por eso el umbral se eligió contando los frames sin recta en los dos videos completos. Con un `maxLineGap` alto, sus segmentos pasan por encima de los huecos entre los trazos.

La tercera es propia de trabajar con video: una detección correcta en cada frame no alcanza si la recta tiembla de un frame al siguiente. El promedio de los últimos 10 frames baja ese movimiento de entre 2,6 y 4,7 píxeles por frame a menos de 1, con un atraso de 4,5 frames. Promediar más frames lo bajaría un poco más, pero la recta quedaría más atrasada respecto de la línea pintada.

El método tiene límites. La región de interés es fija y supone que la cámara no cambia de posición y que el auto va por el centro de un carril: en un cambio de carril, las líneas saldrían del trapecio, y del lado derecho el margen ya es chico. Cada línea se modela con una recta, así que no sirve para curvas. La recta de cada lado es un promedio, y un promedio no distingue un segmento equivocado de uno bueno: si un auto se metiera en la región de interés con bordes de pendiente parecida a la del carril, correría la recta. Y los umbrales de Canny y de Hough se ajustaron para estos dos videos, de día y con el asfalto oscuro: con otra iluminación habría que revisarlos.
