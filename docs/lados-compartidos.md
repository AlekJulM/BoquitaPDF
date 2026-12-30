# Figuras que comparten un lado

Dos figuras opacas pegadas tapan entre las dos los píxeles por los que pasa su lado común. Si cada una se mezcla con lo que hay debajo
según la parte `b` que cubre, el fondo se sigue viendo en `(1 - b1)(1 - b2)` del píxel: una costura que no está en el dibujo. Pasa en
mapas, mallas, logotipos partidos en trozos y degradados hechos con tiras, y es lo mismo cuando una figura se pinta dos veces encima de
sí misma.

## Cómo se sabe que comparten un lado

Los rellenos opacos seguidos esperan en una cola corta (`src/pgb_run.inc`). Al llegar cada uno, sus lados se buscan entre los de los
anteriores:

1. **Lados iguales**, por los dos extremos.
2. **Lados que solo comparten un trozo**, por los puntos en los que su recta cruza una de cada ocho filas o columnas; los verticales y los
   horizontales, por su recta.

En el centro del trozo común se mira a qué lado queda cada figura. Los rectángulos entran juntos, y si el lado común separa dos de
ellos se guarda el color de cada parte. No se supone nada a partir de la cobertura: o los trazados dicen que el lado es el mismo, o se
pinta como siempre.

## Qué se guarda

Solo de los píxeles por los que pasan esos lados (`src/pgb_seams.c`): qué parte es de cada figura, con su color, y qué parte sigue siendo
del fondo. Una figura nueva quita primero lo que está de su mismo lado, después el fondo que queda libre, y solo entonces lo demás.

Los pintores no lo saben. El píxel se vacía antes de pintar, el pintor deja en él el color por lo que cubre, y con eso se hace la mezcla.
Lo guardado deja de valer si los bytes de la página ya no son los que se vieron. La salida es la misma con cualquier número de hilos.

## Rectángulos de recorte que se tocan

Una imagen partida en trozos, cada uno con su recorte, tenía el mismo problema en la junta. De un recorte rectangular se sabe qué parte
del píxel ocupa, así que lo que hay fuera sale de la media y de lo de dentro. Si el recorte siguiente queda fuera del anterior, se pinta
sobre eso (`inside_beside` en `src/pgb_inside.inc`).

## Comprobación

`tests/shared_sides.py` compara con las mismas páginas resueltas en 256 puntos por píxel. Diferencia media de la peor de ocho páginas,
de 0 a 255:

| Páginas | Antes | Ahora |
| --- | ---: | ---: |
| Mallas de triángulos y cuadriláteros | 1.559 | 0.057 |
| Mallas finas | 2.985 | 0.121 |
| Abanicos | 0.471 | 0.027 |
| La misma figura varias veces | 0.663 | 0.014 |
| Un hueco y lo que lo llena | 0.346 | 0.019 |
| Tiras estrechas | 5.138 | 0.300 |
| Figuras junto a rectángulos | 0.419 | 0.063 |
| Lados que comparten solo un trozo | 1.054 | 0.107 |
| Curvas con el mismo borde | 0.163 | 0.012 |
| Trozos con su propio recorte | 0.370 | 0.011 |

De 1273 documentos reales cambian unos cuarenta. En los píxeles que cambian, medidos contra la misma página ocho veces mayor, todos
quedan más cerca salvo uno de 20 píxeles; por ejemplo, `annotation-choice-widget.pdf` pasa de 43.8 a 1.3 y `S2.pdf` de 22.6 a 0.3.

Las figuras menores que un píxel no pasan por la cola: se suman directamente, como si estuvieran puestas al azar.
