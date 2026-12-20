# BoquitaPDF

Librería y motor de renderizado PDF escrito desde cero en C11, sin depender de MuPDF, PDFium, Poppler ni de librerías externas de terceros (en Linux solo enlaza `libc`, `libm` y `pthreads`; en macOS aprovecha además `libz` y `libdispatch` del sistema cuando están disponibles). El nombre es un pequeño homenaje a mi gatita.

La idea detrás del motor es bastante directa: la mayoría de visores rinden bien con documentos normales, pero se bloquean o disparan varios gigabytes de RAM en cuanto aparece una imagen gigante, un árbol de páginas enorme, un plano con millones de trazos o funciones PostScript pesadas. En lugar de asumir que eso solo se resuelve metiendo más memoria, BoquitaPDF procesa los streams en oleadas acotadas y reduce todo lo que el propio estándar ISO 32000 permite evaluar de forma exacta antes de rasterizar.

## Qué ofrece

- API en C11 simple y autocontenida (`include/boquitapdf.h`) pensada para integrarse como biblioteca estática (`boquitapdf::boquitapdf`) o ejecutarse desde su CLI (`boquitapdf`).
- Memoria acotada incluso con archivos de varios GB: lectura por ventanas y descompresión paralela en streaming fusionada con el filtro de caja en L1 para no volcar imágenes descomprimidas en RAM.
- Paralelismo nativo multi-hilo (`libdispatch` en macOS, pool persistente de `pthreads` en Linux) y rutas vectorizadas en ARM64 NEON y x86_64 AVX2.
- Soporte para características exigentes de ISO 32000: tablas xref clásicas y `/Type /XRef`, object streams (`/ObjStm`), árboles `/Pages` profundos con herencia de atributos, Form XObjects anidados, patrones de mosaico tipo 1, sombreados de malla Gouraud tipo 5, funciones PostScript tipo 4, grupos de transparencia y modos de fusión.

## Arquitectura

El motor está organizado en 10 módulos dentro de `src/`:

- `src/pgb_deflate.c`: descompresor RFC 1951 paralelo sobre un único stream DEFLATE. Localiza fronteras de bloques dinámicos en paralelo mediante filtrado SWAR de 64 bits y validación de Kraft, decodifica en oleadas acotadas con `pread()` asíncrono en doble búfer, tabla Huffman raíz de 11 bits empaquetada hasta 3 literales por búsqueda (`pack3`) y, en macOS, combina `libz` del sistema con reconstrucción de diccionario por doble sonda (`D0`/`D1`) de 3 pasos hasta 256 KiB y respaldo SIMD sin LUT (`NEON`/`AVX2`).
- `src/pgb_pdf.c`: analizador de estructura PDF, soporte de revisiones incrementales con tombstones de objetos libres (`/Prev`) y referencias híbridas (`/XRefStm`), herencia de `/MediaBox`, `/CropBox`, `/Rotate` y `/Resources`, decodificación de escapes `#xx` en nombres, descompresión paralela de streams `/Type /XRef` con filtro PNG in-place desenrollado/NEON e indexación paralela con work-stealing para árboles `/Pages` profundos.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4. Levanta tanto bucles iterativos en SSA canónica (con detección exacta de ciclos en IEEE-754 vía Brent, cortocircuito estático, certificado algebraico en el anillo de polinomios con discos euclidianos sin wrapping para refinamiento adaptativo por tiles, JIT ARM64 NEON / x86_64 AVX2 y caché atómica de paleta de 64 KiB) como recurrencias polinómicas modulares con clave (compiladas en ARM64 a un JIT heterogéneo dual-issue que corre 12 vectores NEON en paralelo con 20 píxeles escalares por tabla en L1D — 116 píxeles por lote — y en x86_64 a AVX2 `VPMULHRSW` de 16 carriles, con verificación exacta del dominio y respaldo escalar completo).
- `src/pgb_clip_lt.c`: motor de recorte y pintado por telescopado temporal de fronteras para secuencias monótonas de recortes cerrados intercalados con pintados uniformes (opacos, translúcidos o con modos de fusión). Mantiene la frontera viva en bloques indexados con envolventes radiales al cuadrado de Bernstein grado 6, certificado de unicidad de cruces Gale-Nikaido en profundidad cero e integración cúbica exacta por teorema de Green en punto fijo Q23 sobre un plano de diferencias de sufijos en paralelo.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta paralelizado por bandas horizontales con cancelación exacta de aristas dirigidas opuestas bit-a-bit (elimina puentes inversos exactos antes del barrido), integración analítica de trazos discontinuos por dos momentos ($D_0, D_1$) independiente del número de periodos, mezcla interior NEON de 8 y 16 píxeles con división exacta por 255, modos de fusión ISO 32000 y fuente vectorial integrada.
- `src/pgb_mesh.c`: evaluación en streaming de sombreados de malla Gouraud tipo 5 con conversión de vértices fusionada en un anillo de 2 filas en caché L1, descarte temprano por quad en una sola lectura, rasterizado en orden inverso del pintor en lotes de 1536 filas con máscara jerárquica de visibilidad 8x8 de 64 bits y caché indexada por transformación CTM y arreglo `/Decode` exactos.
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 con promedio de color exacto por compresión de coordenadas 2D, salto exacto de niveles para zooms extremos y quadtree afín por tiles en paralelo sin búfer intermedio (soporta rotaciones y cizalladuras arbitrarias).
- `src/pgb_render.c`: intérprete continuo de streams de contenido (`/Contents [...]` sin inyección artificial de saltos de línea, escapes `#xx` en nombres, escala CTM cacheada, ruta rápida inline para trazos simples y cierre unificado de los 10 operadores terminadores de trazado según ISO 32000-1), caché de Form XObjects y máscaras suaves por CTM exacta, y reducción de imágenes de alta resolución con verificación estricta de `/ColorSpace` y `/Decode` identidad.
- `src/pgb_threads.c` y `src/pgb_api.c`: capa de concurrencia (planificación enfocada en P-cores en Apple Silicon vía `hw.perflevel0.logicalcpu` y pool persistente de `pthreads` en Linux) y API pública en C.

## Compilación e integración

Requiere CMake >= 3.22 y un compilador C11 (Clang o GCC):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Uso desde la CLI (renderiza las páginas pedidas a PPM ajustando el lado mayor a los píxeles indicados):

```sh
./build/boquitapdf documento.pdf 1000 salida 1
```

Integración como librería con CMake `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
  boquitapdf
  GIT_REPOSITORY https://github.com/AlekJulM/BoquitaPDF.git
  GIT_TAG v1.5.1
  GIT_SHALLOW ON
)
set(BOQUITA_BUILD_CLI OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(boquitapdf)

target_link_libraries(mi_app PRIVATE boquitapdf::boquitapdf)
```

Ejemplo mínimo en C usando `include/boquitapdf.h`:

```c
#include "boquitapdf.h"
#include <stdlib.h>

pgb_doc *doc = pgb_open_file("documento.pdf", NULL, 0);
if (doc) {
    pgb_page_box box;
    if (pgb_page_info(doc, 0, &box) == 0) {
        int w = 1000, h = 1000;
        uint8_t *rgba = malloc((size_t)w * (size_t)h * 4);
        pgb_render_opts opts = { .bg_rgba = 0xFFFFFFFFu, .threads = 0 };
        if (rgba && pgb_render_page_rgba(doc, 0, w, h, &opts, rgba) == 0) {
            /* buffer RGBA listo */
        }
        free(rgba);
    }
    pgb_close(doc);
}
```

## Pruebas de estrés

Para validar corrección, tiempo de respuesta y consumo de memoria bajo casos límite, la CI ejecuta la batería pública de [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) con semillas aleatorias nuevas en cada corrida (12 documentos y 15 sesiones generadas dinámicamente que cubren imágenes de 46k x 46k px, 1 millón de páginas anidadas, 36 millones de triángulos en mallas Gouraud, patrones de 42 niveles con zoom 10^20, funciones PostScript de más de 1.1 millones de operadores, 100 000 recortes anidados y trazos sub-píxel unidos por puentes).

Medición de `v1.5.1` sobre los 12 documentos a tamaño completo (~3 GB en total, semilla `8686147`) en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU):

| Caso de estrés | Tiempo (ms) | CPU (ms) | Pico RSS |
| :--- | ---: | ---: | ---: |
| `fractal/portada` (Form XObjects recursivos) | 56.3 | 120 | 37.3 MB |
| `gigapixel/portada` (imagen RGB de 2.5 GB) | 7667.8 | 17 753 | 87.4 MB |
| `abismo/portada` (plano de 92 MB, 381 km) | 1016.9 | 1819 | 107.2 MB |
| `malla/portada` (36M triángulos Gouraud, 106 MB) | 636.4 | 1228 | 115.9 MB |
| `infinito/portada` (1M páginas, 330 MB) | 101.1 | 172 | 114.6 MB |
| `infinito/aleatoria` (página aleatoria en 1M) | 633.4 | 1360 | 132.1 MB |
| `infinito/honda` (página 999 999) | 491.2 | 1204 | 127.8 MB |
| `babel/portada` (patrones anidados, 42 niveles) | 27.3 | 64 | 10.5 MB |
| `babel/zoom` (ampliación 10^20) | 27.7 | 67 | 10.5 MB |
| `oraculo/portada` (PostScript tipo 4, 428k ops) | 176.7 | 497 | 25.9 MB |
| `firmamento/portada` (PostScript tipo 4, trampas sin) | 543.8 | 1563 | 33.2 MB |
| `enigma/portada` (100k rondas Feistel, 1.13M ops) | 2329.5 | 6851 | 49.5 MB |
| `guiones/portada` (10^13 guiones sub-píxel) | 16.4 | 30 | 9.6 MB |
| `ovillo/portada` (1M aristas con puentes) | 696.1 | 1848 | 94.6 MB |
| `cebolla/portada` (100k recortes anidados) | 2184.3 | 3540 | 24.6 MB |
| **Total (15 sesiones, todas verificadas)** | **16 605.1** | **38 116** | **<= 132.1 MB** |

En la suite de CI (tanto en macOS arm64 como en Ubuntu x86_64, generando semillas aleatorias en cada corrida) las 15 sesiones pasan con cero avisos de compilación en AppleClang y GCC (`enigma` con MAE `0.00`, `firmamento` con MAE `0.01`, `cebolla` con MAE `0.11` contra las referencias exactas). El adaptador listo para usar el motor dentro de `pdf-arena` está en [adapters/pdf-arena/](adapters/pdf-arena/).

## Licencia

MIT.
