# Dónde acaban las imágenes

Una imagen derecha acaba en un píxel entero, para que las tiras en que muchos programas parten una foto casen sin costura.
Esa regla se aplicaba también a lo que no es una foto, y ahí era un error:

- **Máscaras (`/ImageMask`).** Son una forma, como un relleno. Las letras de las fuentes Type 3 de mapa de bits, las de los PDF
  antiguos de TeX, perdían la fila o la columna que solo tomaban en parte. Ahora cubren cada píxel por área.
- **Imágenes giradas.** Su borde salía dentado. Ahora el píxel del borde vale lo que cubren los dos pares de semiplanos, con el
  área exacta de cada semiplano (`half_plane` en `src/pgb_rast.c`).

Dos reglas evitan los errores que el área trae consigo:

1. **Lados que siguen en otra imagen.** Si un lado cae sobre el de una de las últimas 32 dibujadas, la segunda toma entero el
   píxel que comparten. Cubrirlo dos veces a medias dejaría ver el fondo, `(1 - a)(1 - b)`, y eso es una costura.
2. **Recorte por el mismo borde.** Word y los navegadores recortan justo por el borde de la imagen. Lo que queda dentro de los
   dos es el menor, no el producto: `min(a, b)` y no `a * b`, que es lo que valdría si no tuvieran relación.

`tests/borders.py` compara con las mismas páginas dibujadas por puntos en numpy, 256 por píxel.

## Los píxeles de un sombreado por función

El centro de cada píxel se lleva al dominio restando primero el origen y escalando después, en ese orden. Al revés se pierden los
últimos bits, y una función con saltos cae del otro lado.

## Medir contra uno mismo

Una página dibujada a ocho veces su tamaño y reducida por área es la verdad de esa página a tamaño normal, también en documentos
reales para los que no hay referencia. Con 1127 documentos a 400 píxeles:

| Documento | Antes | Ahora |
| --- | ---: | ---: |
| `perf_text_type3_bitmap.pdf` | 15.76 | 0.90 |
| `issue918.pdf` (TeX) | 2.04 | 0.04 |
| `issue14999_reduced.pdf` | 1.37 | 0.03 |
| `perf_images_stencil_masks.pdf` | 1.40 | 0.23 |
| Media de todos | 0.293 | 0.271 |

La cifra es la diferencia media por canal, de 0 a 255.
