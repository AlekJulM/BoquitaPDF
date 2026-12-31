# BoquitaPDF

Librería y motor de renderizado PDF escrito desde cero en C11, sin depender de MuPDF, PDFium, Poppler ni de librerías externas de terceros (en Linux solo enlaza `libc`, `libm` y `pthreads`; en macOS aprovecha además `libz` y `libdispatch` del sistema cuando están disponibles). El nombre es un pequeño homenaje a mi gatita.

La idea detrás del motor es bastante directa: la mayoría de visores rinden bien con documentos normales, pero se bloquean o disparan varios gigabytes de RAM en cuanto aparece una imagen gigante, un árbol de páginas enorme, un plano con millones de trazos o funciones PostScript pesadas. En lugar de asumir que eso solo se resuelve metiendo más memoria, BoquitaPDF procesa los streams en oleadas acotadas y reduce todo lo que el propio estándar ISO 32000 permite evaluar de forma exacta antes de rasterizar.

## Qué ofrece

- API en C11 simple y autocontenida (`include/boquitapdf.h`) pensada para integrarse como biblioteca estática (`boquitapdf::boquitapdf`) o ejecutarse desde su CLI (`boquitapdf`).
- Memoria acotada incluso con archivos de varios GB: lectura por ventanas y descompresión paralela en streaming fusionada con el filtro de caja en L1 para no volcar imágenes descomprimidas en RAM.
- Paralelismo nativo multi-hilo (`libdispatch` en macOS, pool persistente de `pthreads` en Linux) y rutas vectorizadas en ARM64 NEON y x86_64 AVX2.
- Soporte amplio de ISO 32000-1: tablas xref clásicas y `/Type /XRef`, object streams (`/ObjStm`), árboles `/Pages` profundos con herencia de atributos, filtros (`FlateDecode` con predictores PNG, `LZWDecode`, `ASCII85Decode`, `ASCIIHexDecode`, `RunLengthDecode`, `CCITTFaxDecode`, `DCTDecode` JPEG baseline y progresivo, `JPXDecode`, `JBIG2Decode` y `BrotliDecode`), documentos cifrados con RC4 y AES, espacios de color (`DeviceRGB`, `DeviceGray`, `DeviceCMYK`, `Indexed`, `Separation`, `DeviceN` y CIE `Lab`), capas opcionales (`/OCProperties`), imágenes en línea (`BI`/`ID`/`EI`), Form XObjects anidados, patrones tipo 1 y 2, sombreados tipos 1, 2, 3, 4, 5, 6 (Coons) y 7 (tensor), funciones PostScript tipo 4, grupos de transparencia, máscaras suaves, modos de fusión y fuentes embebidas (`Type3`, `TrueType`, `Type0`/`CIDFontType2`, `CFF`/`Type1C` y `Type1`).

## Arquitectura

La [arquitectura de Bandas](docs/bandas.md) conserva la geometría de los rectángulos hasta integrar su composición sobre cada píxel. La nota explica las transferencias exactas de 8 bits, los límites de memoria, las rutas generales y cómo repetir las pruebas de precisión.

La nota sobre [franjas y puntos](docs/franjas-y-puntos.md) explica cómo esos rectángulos se dibujan en paralelo con el resto de la página y cómo se mezclan las capas dentro de otras capas.

La nota sobre [los bordes por área](docs/bordes-por-area.md) cuenta dónde acaban las máscaras y las imágenes giradas, y cómo casan las tiras sin costura.

La nota sobre [lo que se pinta dentro de un recorte](docs/dentro-del-recorte.md) explica por qué varias pinturas bajo el mismo recorte no dejan ver el fondo en su borde.

La nota sobre [rellenar y trazar una figura](docs/rellenar-y-trazar.md) explica por qué un relleno y su trazo del mismo color son una sola figura, y cómo se trazan las curvas cerradas con plumas anchas.

La nota sobre [las formas que se cruzan](docs/union-de-formas.md) explica cómo se mide lo que cubren juntas miles de formas de un mismo trazado, cuándo es exacto y cómo se comprueba cuando no.

La nota sobre [las figuras que comparten un lado](docs/lados-compartidos.md) explica por qué no se ve el fondo entre dos figuras pegadas y cómo se sabe que lo están.

La nota sobre [los números](docs/numeros.md) demuestra que cada decimal, con las cifras que tenga, da el doble más cercano, y dice qué pasa con los que no caben.

Estos son los módulos principales dentro de `src/`:

- `src/pgb_deflate.c`: descompresor RFC 1951 paralelo sobre un único stream DEFLATE. Localiza fronteras de bloques dinámicos en paralelo mediante filtrado SWAR de 64 bits y validación de Kraft, decodifica en oleadas acotadas L2-residentes (3 a 5 MiB) con `pread()` asíncrono en doble búfer, entrega por oleada completa para reducir barreras de sincronización, tabla Huffman raíz unificada de 12 bits y, en macOS, combina `libz` del sistema con reconstrucción de diccionario por doble sonda (`D0`/`D1`) de 3 pasos, liberación diferida segura de búferes auxiliares y respaldo SIMD sin LUT (`NEON`/`AVX2`).
- `src/pgb_filters.c`: decodificadores autocontenidos en C11 para `ASCII85Decode`, `LZWDecode` (9 a 12 bits con `EarlyChange` y predictores PNG), `CCITTFaxDecode` (ITU-T T.6 Grupo 4 y T.4 1D con soporte de `ImageMask` y `/Decode`) y `DCTDecode` (JPEG baseline y progresivo), todos acotados en memoria frente a flujos malformados.
- `src/pgb_pdf.c`: analizador de estructura PDF endurecido frente a entradas hostiles y ciclos (`/Prev`, `/XRefStm`, árboles `/Pages` con detección de ciclos de Brent en memoria O(1), referencias indirectas y `/ObjStm`), lectura de `/OCProperties`, herencia de `/MediaBox`, `/CropBox`, `/Rotate` y `/Resources`, escapes `#xx` en nombres, resolución selectiva de `/ObjStm` con `pread()` por rangos y recorrido paralelo por segmentos verificados para árboles `/Pages` profundos.
- `src/pgb_number.c` y `src/pgb_five.inc`: lectura exacta de números decimales de cualquier longitud, con aritmética entera, y su tabla de potencias de cinco.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4. Levanta tanto bucles iterativos en SSA canónica (con detección exacta de ciclos en IEEE-754 vía Brent, cortocircuito estático, certificado algebraico en el anillo de polinomios y refinamiento jerárquico de tiles con cotas ajustadas de periodo, JIT ARM64 NEON / x86_64 AVX2, caché atómica de paleta de 64 KiB y reparto fino) como recurrencias polinómicas modulares con clave (compiladas en ARM64 a un JIT heterogéneo dual-issue de 116 píxeles por lote y en x86_64 a AVX2 `VPMULHRSW` de 16 carriles, con verificación exacta del dominio y respaldo escalar completo).
- `src/pgb_clip_lt.c`: motor de recorte y pintado por telescopado temporal de fronteras para secuencias monótonas de recortes cerrados intercalados con pintados uniformes (incluyendo modo overlay RGBA de 4 canales sobre fondos arbitrarios no uniformes y estados `q`/`Q`). Certifica discos cúbicos exactos en doble precisión y materializa cadenas largas por tiles 8x8 con mini-bloques L1 y sobremuestreo adaptativo 4x4 en borde, manteniendo además el respaldo general por envolventes radiales de Bernstein grado 6, Gale-Nikaido e integración cúbica exacta por teorema de Green.
- `src/pgb_union.c`: lo que cubren juntas las formas de un trazado que se cruzan por toda la página, exacto por píxel cuando son pocas y por direcciones cuando son cientos de miles.
- `src/pgb_seams.c` y `src/pgb_run.inc`: figuras opacas que comparten un lado, sin costura entre ellas.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta paralelizado por bandas horizontales con búferes en pila L1D para trazados de alta resolución, relleno paralelo NEON de rectángulos alineados a ejes, cancelación exacta de aristas dirigidas opuestas bit-a-bit, barrido continuo exacto por píxel con índice global CSR por fila y bucket sort O(m) para trayectos densos auto-solapados, cuadratura exacta de polígonos y segmentos sobre píxel cuadrado (`sq_proj_cdf`), trazos degenerados de longitud cero con extremo redondo (ISO 32000-1 §8.4.3.3), integración analítica de trazos discontinuos por dos momentos ($D_0, D_1$) con división entera exacta por periodo, mezcla interior NEON de 8 y 16 píxeles con división exacta por 255, modos de fusión ISO 32000 y fuente vectorial integrada.
- `src/pgb_mesh.c`: evaluación de sombreados de malla tipo 4 (triángulos libres), tipo 5 (retícula en streaming con anillo de 2 filas en L1, orden inverso del pintor en lotes de 1024 filas, máscara jerárquica 8x8 de 64 bits y caché por CTM/`/Decode`), tipo 6 (parches de Coons) y tipo 7 (parches tensoriales bicúbicos).
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 en precisión `double` con promedio de color exacto por compresión de coordenadas 2D, salto exacto de niveles para zooms extremos, cociente exacto de retícula finita $\mathbb{Z}^2 / \Lambda$ para patrones periódicos alineados, quadtree afín por tiles en paralelo sin búfer intermedio y cuadratura regular 4x4 exacta en píxeles de frontera.
- `src/pgb_font.c`: motor de fuentes embebidas en C11 puro para fuentes `Type3` (`/CharProcs`), `TrueType` (`/FontFile2` SFNT con contornos simples y compuestos elevados a cúbicas y tablas `cmap` 0/4/6/12), `Type0` (`/CIDFontType2` con `Identity-H` y `/CIDToGIDMap`), `CFF`/`Type1C` (`/FontFile3` con intérprete Type 2 CharString) y `Type1` (`/FontFile` con descifrado `eexec` e intérprete Type 1 CharString).
- `src/pgb_jpx.c`, `src/pgb_jbig2.c` y `src/pgb_brotli.c`: decodificadores propios de JPEG 2000, JBIG2 y Brotli.
- `src/pgb_color.c`: espacios de color y funciones PDF compiladas una sola vez por documento.
- `src/pgb_icc.c` y `src/pgb_cmyk_profile.h`: conversión a sRGB con perfiles ICC (tablas `mft1`, `mft2` y `mAB` para CMYK; curvas y matriz para RGB y gris) y el perfil de imprenta CC0 que se usa con `DeviceCMYK`.
- `src/pgb_std_fonts.c`, `src/pgb_font_tables.h` y `src/pgb_cjk_tables.c`: contornos de las 14 fuentes estándar, tablas de codificación y CMaps predefinidos de chino, japonés y coreano.
- `src/pgb_render.c`: intérprete continuo de streams de contenido con IR paralelo por oleada completa (cortes seguros en fronteras de sentencia y subtrayecto, evaluación en pila de polígonos pequeños con detección exacta de cúbicas colineales, salto sin parseo numérico de texto sub-píxel y máscara sub-píxel 4x4 paralela con recorte rectangular exacto para nubes de puntos de longitud cero), renderizado directo sobre el búfer de salida, eliminación diferida del primer borrado de fondo en superficies grandes, renderizado directo de Form XObjects fríos a alta resolución (zoom 4000 px), soporte de espacios de color (`Separation`, `DeviceN`, `Indexed`, CIE `Lab`), funciones PDF tipos 0/2/3/4, capas opcionales (`BMC`/`BDC`/`EMC`), imágenes en línea (`BI`/`ID`/`EI`), sombreados axiales/radiales y patrones de sombreado tipo 2, caché de Form XObjects compartidos y máscaras suaves por CTM exacta, y reducción en streaming de imágenes gigantes sobre cualquier rectángulo destino alineado a ejes.
- `src/pgb_threads.c` y `src/pgb_api.c`: capa de concurrencia (planificación en P-cores para oleadas con barrera y despacho sobre todos los núcleos lógicos para tareas finas sin barrera en Apple Silicon, más pool persistente de `pthreads` en Linux) y API pública en C.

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
  GIT_TAG v3.3.0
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

Para validar corrección, tiempo de respuesta y consumo de memoria bajo casos límite, la CI ejecuta la batería pública de [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) con semillas aleatorias nuevas en cada corrida (13 documentos y 16 sesiones generadas dinámicamente que cubren imágenes de 46k x 46k px, 1 millón de páginas anidadas, 36 millones de triángulos en mallas Gouraud, patrones de 42 niveles con zoom 10^20, funciones PostScript de más de 1.1 millones de operadores, 100 000 recortes anidados y trazos sub-píxel unidos por puentes).

Tiempos de la 3.3.0 en un contenedor Linux x86_64 de 4 núcleos en reposo (semilla `730155284`):

| Caso de estrés | Tiempo (s) | CPU (s) |
| :--- | ---: | ---: |
| `fractal/portada` (Form XObjects recursivos) | 0.57 | 2.15 |
| `gigapixel/portada` (imagen RGB gigante) | 10.65 | 24.39 |
| `abismo/portada` (plano con millones de trazos y letras) | 1.27 | 3.94 |
| `malla/portada` (triángulos Gouraud) | 0.82 | 2.78 |
| `infinito/portada` (1M páginas) | 0.15 | 0.28 |
| `infinito/aleatoria` (página aleatoria en 1M) | 0.74 | 2.52 |
| `infinito/honda` (página 999 999) | 0.62 | 2.05 |
| `babel/portada` (patrones anidados, 42 niveles) | 0.88 | 3.39 |
| `babel/zoom` (ampliación 10^20) | 0.64 | 2.44 |
| `oraculo/portada` (PostScript tipo 4) | 1.82 | 7.16 |
| `firmamento/portada` (PostScript tipo 4, trampas sin) | 0.62 | 2.30 |
| `enigma/portada` (100k rondas Feistel) | 1.42 | 5.18 |
| `guiones/portada` (10^13 guiones sub-píxel) | 0.03 | 0.07 |
| `ovillo/portada` (1M aristas con puentes) | 0.94 | 3.09 |
| `cebolla/portada` (100k recortes anidados) | 1.04 | 3.25 |
| `helipuerto/portada` (nube de puntos) | 1.06 | 3.91 |
| **Total** | **23.27** | **68.90** |

Frente a la 3.2.1, en la misma máquina, `ovillo`, `cebolla` y `helipuerto` tardan un tercio o menos y `abismo` dos tercios. `fractal` es la excepción: tarda un 18 % más.

En la suite de CI (macOS arm64, Ubuntu x86_64 y Ubuntu arm64, generando semillas aleatorias en cada corrida) se verifican con cero avisos de compilación en AppleClang y GCC los ejes de la arena: 239/239 pruebas de conformidad ISO 32000-1, las páginas corrientes, 277/277 PDFs hostiles más 150/150 ficheros de fuzzing bajo AddressSanitizer y UBSan sin cierres ni cuelgues ni errores de sanitizer, latencias interactivas de scroll/salto/zoom 4000 px en `pergamino`, las sesiones de estrés con sus referencias exactas y los casos a escala completa (`malla` de 36M triángulos, `abismo` de 520 MB, `helipuerto` de 22.5M puntos y `gigapixel` con margen). El adaptador listo para usar el motor dentro de `pdf-arena` está en [adapters/pdf-arena/](adapters/pdf-arena/).

## Licencia

MIT. Los contornos de las fuentes estándar vienen de PDFium (BSD de 3 cláusulas), el diccionario de Brotli es el del propio formato y los CMap predefinidos son los de Adobe (BSD de 3 cláusulas); sus licencias están en [licenses/](licenses/).
