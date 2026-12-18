# PDF Go Brrr

Librería y motor de renderizado PDF escrito desde cero en C11, sin depender de MuPDF, PDFium, Poppler ni de librerías externas de terceros (en Linux solo enlaza `libc`, `libm` y `pthreads`; en macOS aprovecha además `libz` y `libdispatch` del sistema cuando están disponibles).

La idea detrás del motor es bastante directa: la mayoría de visores rinden bien con documentos normales, pero se bloquean o disparan varios gigabytes de RAM en cuanto aparece una imagen gigante, un árbol de páginas enorme, un plano con millones de trazos o funciones PostScript pesadas. En lugar de asumir que eso solo se resuelve metiendo más memoria, PDF Go Brrr procesa los streams en oleadas acotadas y reduce todo lo que el propio estándar ISO 32000 permite evaluar de forma exacta antes de rasterizar.

## Qué ofrece

- API en C11 simple y autocontenida (`include/pdfgobrrr.h`) pensada para integrarse como biblioteca estática (`pdfgobrrr::pdfgobrrr`) o ejecutarse desde su CLI (`pdfgobrrr`).
- Memoria acotada incluso con archivos de varios GB: lectura por ventanas y descompresión en streaming para no volcar streams completos en RAM.
- Paralelismo nativo multi-hilo (`libdispatch` en macOS, pool persistente de `pthreads` en Linux) y rutas vectorizadas en ARM64 NEON y x86_64 AVX2.
- Soporte para características exigentes de ISO 32000: tablas xref clásicas y `/Type /XRef`, object streams (`/ObjStm`), árboles `/Pages` profundos con herencia de atributos, Form XObjects anidados, patrones de mosaico tipo 1, sombreados de malla Gouraud tipo 5, funciones PostScript tipo 4, grupos de transparencia y modos de fusión.

## Arquitectura

El motor está organizado en 9 módulos dentro de `src/`:

- `src/pgb_deflate.c`: descompresor RFC 1951 paralelo sobre un único stream DEFLATE. Localiza fronteras de bloques dinámicos en paralelo mediante filtrado SWAR de 64 bits y validación de Kraft, decodifica de forma especulativa en oleadas leídas con `pread()` asíncrono en doble búfer y pasa a un bucle sin marcadores apenas se resuelve la ventana de 32 KiB. En macOS combina la ruta de ventana conocida con `libz` del sistema y un búfer circular de 2 MB entre productor y consumidor para streams de contenido muy grandes.
- `src/pgb_pdf.c`: analizador de estructura PDF, indexación O(1) sobre streams `/Type /XRef` sin desempaquetar millones de entradas en memoria, lectura acotada de `/ObjStm` con caché LRU e indexación paralela con work-stealing para árboles `/Pages` profundos.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4. Ejecuta la pila simbólicamente hacia una representación SSA canónica, pliega condicionales repetidos en bucles, detecta ciclos exactos en IEEE-754 mediante Brent sobre recurrencias puras y genera código máquina nativo ARM64 o x86_64 para el bucle interno.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta, integración de trazos discontinuos sub-píxel por proporción de tinta, acumulación paralela por bandas para geometría más fina que un píxel, modos de fusión ISO 32000 y fuente vectorial integrada.
- `src/pgb_mesh.c`: evaluación en streaming de sombreados de malla Gouraud tipo 5 directamente desde el descompresor paralelo, rasterizados por franjas respetando el orden de pintado y con caché para reutilización en máscaras.
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 con cálculo bottom-up de color medio ponderado por área y salto exacto de niveles cuando toda la vista cae dentro de una sola celda.
- `src/pgb_render.c`: intérprete de contenido en streaming, caché de Form XObjects según su tamaño proyectado en pantalla y reducción de imágenes de alta resolución mediante filtro de caja SIMD con una sola fila acumuladora en caché L1.
- `src/pgb_threads.c` y `src/pgb_api.c`: capa de concurrencia y API pública en C.

## Compilación e integración

Requiere CMake >= 3.22 y un compilador C11 (Clang o GCC):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Uso desde la CLI (renderiza las páginas pedidas a PPM ajustando el lado mayor a los píxeles indicados):

```sh
./build/pdfgobrrr documento.pdf 1000 salida 1
```

Integración como librería con CMake `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
  pdf_go_brrr
  GIT_REPOSITORY https://github.com/AlekJulM/pdf-go-brrr.git
  GIT_TAG v1.0.0
  GIT_SHALLOW ON
)
set(PGB_BUILD_CLI OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(pdf_go_brrr)

target_link_libraries(mi_app PRIVATE pdfgobrrr::pdfgobrrr)
```

Ejemplo mínimo en C usando `include/pdfgobrrr.h`:

```c
#include "pdfgobrrr.h"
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

Para validar corrección, tiempo de respuesta y consumo de memoria bajo casos límite, la CI ejecuta la batería pública de [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) con semillas aleatorias nuevas en cada corrida (9 documentos generados dinámicamente que cubren imágenes de 46k x 46k px, 1 millón de páginas anidadas, 36 millones de triángulos en mallas Gouraud, patrones de 42 niveles con zoom 10^20, funciones PostScript de 410k operadores y trazos sub-píxel).

Medición de `v1.0.0` sobre los 9 documentos a tamaño completo (~3 GB en total, semilla `8752892`) en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU):

| Caso de estrés | Tiempo (ms) | CPU (ms) | Pico RSS |
| :--- | ---: | ---: | ---: |
| `fractal/portada` (Form XObjects recursivos) | 86.1 | 105 | 37.1 MB |
| `gigapixel/portada` (imagen RGB de 2.5 GB) | 9109.9 | 18 974 | 139.9 MB |
| `abismo/portada` (plano de 100 MB, 381 km) | 868.7 | 1424 | 68.7 MB |
| `malla/portada` (36M triángulos Gouraud, 106 MB) | 805.1 | 1800 | 94.8 MB |
| `infinito/portada` (1M páginas, 330 MB) | 90.3 | 96 | 74.8 MB |
| `infinito/aleatoria` (página 982 335) | 518.3 | 1072 | 98.2 MB |
| `infinito/honda` (página 999 999) | 586.3 | 1179 | 93.8 MB |
| `babel/portada` (patrones anidados, 42 niveles) | 36.5 | 77 | 13.3 MB |
| `babel/zoom` (ampliación 10^20) | 36.1 | 89 | 13.3 MB |
| `oraculo/portada` (PostScript tipo 4, 410k ops) | 161.0 | 449 | 25.8 MB |
| `guiones/portada` (10^13 guiones sub-píxel) | 12.4 | 23 | 9.6 MB |
| `ovillo/portada` (1M aristas sub-píxel) | 152.2 | 338 | 42.1 MB |
| **Total (12 sesiones, todas verificadas)** | **12 462.9** | **25 626** | **<= 139.9 MB** |

En la misma suite de CI en Ubuntu x86_64 (variante rápida con semillas aleatorias) las 12 sesiones completan en menos de 1 segundo (`997.2 ms`) con cero avisos de compilación tanto en AppleClang como en GCC. El adaptador listo para usar el motor dentro de `pdf-arena` está en [adapters/pdf-arena/](adapters/pdf-arena/).

## Licencia

MIT.
