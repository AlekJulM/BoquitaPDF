# Franjas y puntos

Esta nota continúa la [arquitectura de Bandas](bandas.md). Describe dos cambios que siguen la misma idea, componer antes de promediar, y la llevan a dos sitios donde no llegaba.

## El campo dentro del plan paralelo

Un campo de rectángulos se dibujaba en cuanto otra cosa se pintaba encima. Eso obligaba a terminar antes todo lo aplazado, y una página que alternaba rectángulos, texto y líneas perdía el reparto por franjas que tenía sin Bandas.

Ahora el campo es una operación más de la lista aplazada (`LATER_FIELD` en [`pgb_font.c`](../src/pgb_font.c)). Al cerrarse se copian sus rectángulos y la lista sigue. Los eventos se ordenan una sola vez, en paralelo con los planes de texto y trazos, y cada franja de 32 filas ejecuta su propio barrido sobre los eventos compartidos, en el orden del PDF, entre las demás operaciones que la tocan.

El resultado no cambia. Cada fila de píxeles se integra con las mismas particiones que en el dibujo directo, y las pruebas exigen los mismos bytes con cualquier número de hilos. Los lotes de más de 256 rectángulos conservan su camino.

## Árboles de capas evaluados en puntos

Un grupo de transparencia que contiene otros grupos se componía capa a capa, y cada capa se promediaba al llegar al píxel de la siguiente. Con mezclas no lineales, como Diferencia o Luminosidad, el promedio de la mezcla no es la mezcla de los promedios. El error no se reduce con más resolución intermedia, porque el sesgo aparece en cada nivel.

[`pgb_tree.inc`](../src/pgb_tree.inc) recorre el grupo con el intérprete normal y anota, por cada capa, su matriz, mezcla, opacidad, máscara y el grupo que pinta. [`pgb_points.inc`](../src/pgb_points.inc) evalúa el árbol en puntos: cada punto del píxel baja por todos los niveles, se mezcla ahí mismo y solo al final se promedian los puntos.

- Los puntos se procesan en tiras de 512 con enteros de 16 bits, con NEON, AVX2 o código portable. Las tres versiones dan los mismos valores.
- Un grupo que se repite muchas veces se guarda como puntos ya mezclados. Los demás se evalúan al vuelo. La reserva total está acotada.
- El número de puntos por lado baja de 16 a 12, 8 o 4 hasta que el trabajo estimado cabe en el presupuesto de la página. Si no cabe, se usa el camino anterior.
- Solo se activa cuando hay grupos dentro de grupos, el grupo no depende del fondo y los bordes de las capas ocupan más del 5 % de lo que cubren. Las páginas corrientes no pasan por aquí.

## Cómo verificar

```sh
python3 tests/trees.py build/boquitapdf
python3 tests/mixed.py build/boquitapdf
```

`trees.py` compara 16 árboles aleatorios con una respuesta independiente, calculada punto a punto con las fórmulas de la norma. `mixed.py` compara 60 páginas de rectángulos, texto, líneas y recortes con 1, 2, 3 y 8 hilos.
