# BoquitaPDF

Librería y motor de renderizado PDF escrito desde cero en C11, sin depender de MuPDF, PDFium, Poppler ni de librerías externas de terceros (en Linux solo enlaza `libc`, `libm` y `pthreads`; en macOS aprovecha además `libz` y `libdispatch` del sistema cuando están disponibles). El nombre es un pequeño homenaje a mi gatita.

La idea detrás del motor es bastante directa: la mayoría de visores rinden bien con documentos normales, pero se bloquean o disparan varios gigabytes de RAM en cuanto aparece una imagen gigante, un árbol de páginas enorme, un plano con millones de trazos o funciones PostScript pesadas. En lugar de asumir que eso solo se resuelve metiendo más memoria, BoquitaPDF procesa los streams en oleadas acotadas y reduce todo lo que el propio estándar ISO 32000 permite evaluar de forma exacta antes de rasterizar.

## Qué ofrece

- API en C11 simple y autocontenida (`include/boquitapdf.h`) pensada para integrarse como biblioteca estática (`boquitapdf::boquitapdf`) o ejecutarse desde su CLI (`boquitapdf`).
- Memoria acotada incluso con archivos de varios GB: lectura por ventanas y descompresión paralela en streaming fusionada con el filtro de caja en L1 para no volcar imágenes descomprimidas en RAM.
- Paralelismo nativo multi-hilo (`libdispatch` en macOS, pool persistente de `pthreads` en Linux) y rutas vectorizadas en ARM64 NEON y x86_64 AVX2.
- Soporte para características exigentes de ISO 32000: tablas xref clásicas y `/Type /XRef`, object streams (`/ObjStm`), árboles `/Pages` profundos con herencia de atributos, Form XObjects anidados, patrones de mosaico tipo 1, sombreados de malla Gouraud tipo 5, funciones PostScript tipo 4, grupos de transparencia y modos de fusión.

## Arquitectura

El motor está organizado en 9 módulos dentro de `src/`:

- `src/pgb_deflate.c`: descompresor RFC 1951 paralelo sobre un único stream DEFLATE. Localiza fronteras de bloques dinámicos en paralelo mediante filtrado SWAR de 64 bits y validación de Kraft, decodifica de forma especulativa en oleadas acotadas leídas con `pread()` asíncrono en doble búfer, resuelve bloques limpios con estrechamiento SIMD sin LUT (`NEON`/`AVX2`) y entrega franjas de 32 KiB residentes en caché L1 sin búferes intermedios en RAM. En macOS combina la ruta de ventana conocida con `libz` del sistema y un búfer circular de 2 MB entre productor y consumidor para streams de contenido muy grandes.
- `src/pgb_pdf.c`: analizador de estructura PDF, descompresión paralela de streams `/Type /XRef` grandes con filtro PNG in-place, indexación O(1) sin desempaquetar millones de entradas en memoria, lectura acotada por rango exacto de `/ObjStm` con caché LRU e indexación paralela con work-stealing para árboles `/Pages` profundos.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4. Ejecuta la pila simbólicamente hacia una representación SSA canónica, pliega condicionales simples y secuencias repetidas multi-bloque en bucles, detecta ciclos exactos en IEEE-754 mediante Brent con delta exacto de contadores (con decimación 1 de 8 en ARM64), aplica cortocircuito estático de rangos acotados y genera código máquina nativo ARM64 NEON (incluida trigonometría en grados sin ramas) o x86_64 AVX2, evaluando cada píxel de forma exacta sin heurísticas de relleno por bordes.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta, integración analítica de trazos discontinuos por dos momentos ($D_0, D_1$) independiente del número de periodos, acumulación paralela por bandas para geometría más fina que un píxel, modos de fusión ISO 32000 y fuente vectorial integrada.
- `src/pgb_mesh.c`: evaluación en streaming de sombreados de malla Gouraud tipo 5 con conversión de vértices fusionada en un anillo de 2 filas en caché L1, rasterizado en orden inverso del pintor con máscara jerárquica de visibilidad 8x8 de 64 bits para descartar sombreado ocluido sin alterar el resultado final, más caché para reutilización en máscaras.
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 con cálculo bottom-up de color medio ponderado por área y salto exacto de niveles cuando toda la vista cae dentro de una sola celda.
- `src/pgb_render.c`: intérprete de contenido en streaming, caché de Form XObjects según su tamaño proyectado en pantalla y reducción de imágenes de alta resolución mediante filtro de caja SIMD alimentado directamente desde las franjas L1 del descompresor paralelo.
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
  GIT_TAG v1.4.0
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

Para validar corrección, tiempo de respuesta y consumo de memoria bajo casos límite, la CI ejecuta la batería pública de [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) con semillas aleatorias nuevas en cada corrida (10 documentos generados dinámicamente que cubren imágenes de 46k x 46k px, 1 millón de páginas anidadas, 36 millones de triángulos en mallas Gouraud, patrones de 42 niveles con zoom 10^20, funciones PostScript de hasta 570k operadores con trampas trigonométricas y trazos sub-píxel).

Medición de `v1.4.0` sobre los 10 documentos a tamaño completo (~3 GB en total, semilla `860008013`) en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU):

| Caso de estrés | Tiempo (ms) | CPU (ms) | Pico RSS |
| :--- | ---: | ---: | ---: |
| `fractal/portada` (Form XObjects recursivos) | 46.8 | 84 | 37.1 MB |
| `gigapixel/portada` (imagen RGB de 2.5 GB) | 7039.1 | 15 538 | 108.8 MB |
| `abismo/portada` (plano de 100 MB, 381 km) | 800.2 | 1271 | 90.1 MB |
| `malla/portada` (36M triángulos Gouraud, 106 MB) | 627.2 | 1275 | 91.7 MB |
| `infinito/portada` (1M páginas, 330 MB) | 85.4 | 134 | 80.8 MB |
| `infinito/aleatoria` (página 982 335) | 514.3 | 1148 | 101.9 MB |
| `infinito/honda` (página 999 999) | 447.4 | 1077 | 99.4 MB |
| `babel/portada` (patrones anidados, 42 niveles) | 39.4 | 94 | 13.2 MB |
| `babel/zoom` (ampliación 10^20) | 43.9 | 108 | 13.3 MB |
| `oraculo/portada` (PostScript tipo 4, 410k ops) | 222.2 | 630 | 25.8 MB |
| `firmamento/portada` (PostScript tipo 4, trampas sin) | 513.2 | 1479 | 33.2 MB |
| `guiones/portada` (10^13 guiones sub-píxel) | 14.3 | 25 | 9.6 MB |
| `ovillo/portada` (1M aristas sub-píxel) | 151.6 | 335 | 42.2 MB |
| **Total (13 sesiones, todas verificadas)** | **10 545.0** | **23 198** | **<= 108.8 MB** |

En la suite de CI (tanto en macOS arm64 como en Ubuntu x86_64, generando semillas aleatorias en cada corrida) las 13 sesiones pasan con cero avisos de compilación tanto en AppleClang como en GCC (`firmamento` con MAE `0.01` contra la referencia exacta). El adaptador listo para usar el motor dentro de `pdf-arena` está en [adapters/pdf-arena/](adapters/pdf-arena/).

## Licencia

MIT.
