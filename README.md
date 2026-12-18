# PDF Go Brrr

Motor de renderizado PDF escrito desde cero en C11, sin MuPDF, sin PDFium, sin Poppler y sin dependencias externas de terceros (en Linux solo usa `libc`, `libm` y `pthreads`; en macOS aprovecha también `libz` del sistema y `libdispatch` si están disponibles). Nació para competir en [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) sin reconocer archivos, sin depender de semillas y resolviendo todo con algoritmos generales sobre ISO 32000.

La diferencia entre un lector tradicional que revienta con estos PDFs y uno que los termina en pocos segundos no es fuerza bruta, sino dejar de hacer trabajo redundante que el propio formato permite reducir de forma exacta.

## Resultados medidos (v1.0.0)

Para no vender humo con proyecciones al aire, estos son los números reales medidos en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU) generando los 9 monstruos a tamaño completo (~3 GB en total, semilla aleatoria `8752892`, 1M de páginas en `infinito` y 2.5 GB en `gigapixel`), corriendo cabeza a cabeza contra `kret-pdf-engine` (`v0.1.0`) en la misma máquina y en caché caliente:

| Sesión | PDF Go Brrr (ms) | PGB RSS | kret-pdf-engine (ms) | kret RSS | Relación | MAE ref / kret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fractal/portada` | 86.1 | 37.1 MB | 85.2 | 64.6 MB | 0.99x | — / 2.11 |
| `gigapixel/portada` (2.5 GB) | 9109.9 | 139.9 MB | 8576.1 | 101.4 MB | 0.94x | — / 0.18 |
| `abismo/portada` (412 MB) | 868.7 | 68.7 MB | 947.1 | 36.7 MB | 1.09x | — / 6.31 |
| `malla/portada` (106 MB) | 805.1 | 94.8 MB | 695.6 | 100.3 MB | 0.86x | — / 0.31 |
| `infinito/portada` (1M págs) | 90.3 | 74.8 MB | 93.0 | 60.5 MB | 1.03x | — / 3.64 |
| `infinito/aleatoria` | 518.3 | 98.2 MB | 480.7 | 65.0 MB | 0.93x | — / 4.62 |
| `infinito/honda` (pág 999 999) | 586.3 | 93.8 MB | 402.3 | 50.9 MB | 0.69x | — / 4.25 |
| `babel/portada` | 36.5 | 13.3 MB | 37.6 | 23.3 MB | 1.03x | 3.19 / 3.17 |
| `babel/zoom` | 36.1 | 13.3 MB | 60.5 | 23.3 MB | 1.68x | 2.68 / 2.71 |
| `oraculo/portada` | 161.0 | 25.8 MB | 145.5 | 39.6 MB | 0.90x | 0.04 / 0.01 |
| `guiones/portada` | 12.4 | 9.6 MB | 17.2 | 21.1 MB | 1.38x | 2.82 / 2.82 |
| `ovillo/portada` | 152.2 | 42.1 MB | 158.6 | 63.7 MB | 1.04x | 0.84 / 0.38 |
| **Total (12 sesiones)** | **12 462.9** | **<= 140 MB** | **11 699.5** | **<= 101 MB** | **0.94x** | **12/12 OK** |

En esa máquina `kret-pdf-engine` sigue adelante en el total por unos 0.76 s (sobre todo en `gigapixel` e `infinito/honda`), hay que darle crédito porque está muy bien hecho. A cambio, PDF Go Brrr gana en 6 de las 12 sesiones (`abismo`, `infinito/portada`, `babel/portada`, `babel/zoom`, `guiones` y `ovillo`) y consume menos RAM en 7 de las 12, manteniéndose siempre por debajo de 140 MB incluso con un PDF de 2.5 GB. En la suite rápida de CI en Ubuntu x86_64 (`ubuntu-latest`) el total queda prácticamente empatado (`1264.6 ms` vs `1250.7 ms`, `0.99x`, ganando en 7 de 12 sesiones). Habrá que ver qué sale en un Mac con más núcleos reales en la arena.

## Qué hay debajo

El código está repartido en 9 archivos dentro de `src/`, cada uno resolviendo una pieza concreta del estándar:

- `src/pgb_deflate.c`: descompresor RFC 1951 paralelo sobre un solo stream DEFLATE. Busca fronteras de bloques dinámicos en paralelo con un filtro SWAR de 64 bits + validación de Kraft, decodifica de forma especulativa por oleadas acotadas leídas con `pread()` asíncrono en doble búfer (para no subir la RAM cuando un stream pasa de varios GB) y cambia a bucle sin marcadores apenas se limpia la ventana de 32 KiB. En macOS combina la ruta de ventana conocida con `libz` del sistema y usa un ring-buffer de 2 MB entre productor y consumidor para streams de contenido gigantes.
- `src/pgb_pdf.c`: lectura sin copias innecesarias, soporte de tablas xref clásicas y streams `/Type /XRef` indexados en O(1) sobre los bytes crudos, lectura por ventanas de `/ObjStm` con caché LRU e indexado paralelo con work-stealing para árboles `/Pages` degenerados de hasta un millón de páginas.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4. Ejecuta la pila simbólicamente hacia una forma SSA canónica, pliega condicionales repetidos en bucles reales, aplica detección exacta de ciclos de Brent en IEEE-754 sobre recurrencias puras y genera código máquina nativo ARM64 (NEON) o x86_64 (AVX2) para el bucle interno.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta, integración de guiones sub-píxel por proporción de tinta, acumulación paralela por bandas para trazos más finos que un píxel, modos de fusión ISO 32000 y fuente vectorial integrada.
- `src/pgb_mesh.c`: sombreados de malla Gouraud tipo 5 en streaming directo desde el descompresor paralelo, rasterizados por franjas paralelas respetando el orden de pintado y con caché para reutilización en máscaras.
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 con cálculo bottom-up del color medio ponderado por área y salto exacto de niveles cuando toda la vista cae dentro de una sola celda (lo que resuelve ampliaciones extremas sin perder precisión).
- `src/pgb_render.c`: intérprete de contenido en streaming, caché de Form XObjects según su tamaño proyectado en pantalla y downsampling de imágenes gigantes con filtro de caja en SIMD manteniendo solo una fila acumuladora en caché L1.
- `src/pgb_threads.c` y `src/pgb_api.c`: paralelismo sobre `dispatch_apply_f` en macOS y pool persistente de `pthreads` en Linux, más la API pública en `include/pdfgobrrr.h`.

## Compilación y uso

Requiere CMake >= 3.22 y un compilador C11 (Clang o GCC):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

El ejecutable `build/pdfgobrrr` habla el mismo protocolo de línea de comandos que los adaptadores de `pdf-arena`:

```sh
./build/pdfgobrrr documento.pdf 1000 salida 1
```

Si solo necesitas la biblioteca estática `pdfgobrrr::pdfgobrrr` (por ejemplo al consumirla desde `FetchContent`), pasa `-DPGB_BUILD_CLI=OFF`. El adaptador listo para `pdf-arena` está en [adapters/pdf-arena/](adapters/pdf-arena/).

## Licencia

MIT.
