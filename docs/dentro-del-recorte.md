# Lo que se pinta dentro de un recorte

Un píxel del borde de un recorte tiene una parte dentro, `a`, y otra fuera. La página guarda la media `P` de las dos, y con un solo
relleno basta con mezclarlo con peso `a`. Con el segundo ya no: el fondo que el primero había tapado vuelve a verse, y tras `n`
rellenos opacos queda un resto `(1 - a)^n` donde debía quedar `1 - a`. Los bordes de las figuras recortadas salían más gruesos o
más finos según cuántas veces se hubiera pintado debajo.

Lo exacto es llevar aparte el color `Q` de la parte de dentro. Una pintura que lo cambia a `Q'` deja en la página

    P + a (Q' - Q)

## Cómo se hace

- **Ningún pintor lo sabe.** Antes de pintar, los píxeles del borde reciben `Q` en lugar de `P`; el pintor deja en ellos
  `Q + a (Q' - Q)`, como siempre, y esa diferencia es la que se suma a la página (`inside_take` e `inside_give` en
  `src/pgb_inside.inc`).
- **Solo cuesta en el borde.** `Q` se guarda en casillas de 8×8 píxeles que se crean cuando algo pinta en ellas. Los bordes de cada
  máscara se buscan una vez, por bandas de 32 filas, y los busca el hilo que primero los necesita.
- **Cuándo deja de valer.** Si los bytes de la página ya no son los que se vieron, otra cosa pintó ahí y se empieza de nuevo.
- **Recortes que se repiten.** El identificador de un recorte sale de sus contornos: el mismo recorte puesto otra vez, o uno sacado
  de él, sigue con lo que había dentro.

La salida es la misma con cualquier número de hilos.

## Un recorte dentro de otro

Lo que dejan pasar dos recortes es el producto de sus partes si sus bordes no tienen relación. Cuando uno sigue el borde del otro es
la menor de las dos, y eso se decide mirando los píxeles de alrededor (`cover_both` en `src/pgb_render.c`). Dos rectángulos dejan
otro rectángulo, que se dibuja como tal. El `/BBox` de un formulario es un recorte como los demás.

## Comprobación

`tests/inside.py` compara con las mismas páginas dibujadas por puntos en numpy, 256 por píxel. Diferencia media en los píxeles del
borde, de 0 a 255, en 100 páginas:

| Páginas | Antes | Ahora |
| --- | ---: | ---: |
| Varias pinturas bajo el mismo recorte | 16.95 | 0.51 |
| Recortes uno dentro de otro | 2.93 | 0.67 |
| Recortes que se cruzan | 0.54 | 0.54 |
| Rectángulos | 0.37 | 0.37 |

En documentos reales, medidos contra ellos mismos a ocho veces su tamaño (1127 a 400 píxeles), mejoran 23 y empeoran 6, ninguno más
de 0.03. Los que más ganan son `perf_paths_clips.pdf` (de 0.845 a 0.424) y `perf_structure_forms.pdf` (de 2.329 a 2.005).
