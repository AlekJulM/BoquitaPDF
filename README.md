# PDF Go Brrr

Motor de renderizado PDF escrito desde cero en C11, sin MuPDF, sin PDFium y sin librerías externas (ni siquiera zlib, solo libc, libm y pthreads). El objetivo es directo: abrir y dibujar los PDFs patológicos de [pdf-arena](https://github.com/devruso-php-caca/pdf-arena) más rápido y con menos memoria que los lectores actuales, sin reconocer archivos ni depender de ninguna semilla.

La diferencia entre un lector común y uno que aguanta estos documentos no está en tener más fuerza bruta, sino en dejar de hacer trabajo matemáticamente innecesario que la propia especificación ISO 32000 permite resolver de forma exacta.

## Cómo funciona

- `src/pgb_deflate.c`: descompresor RFC 1951 propio con búfer de bits de 64 bits, tabla Huffman primaria de 11 bits, copias LZ77 en bloques SIMD de 16 bytes y descompresión paralela de un solo stream (búsqueda paralela de bloques dinámicos por validación de Kraft + transición automática a bucle sin marcadores en cuanto se limpia la ventana de 32 KiB). Corre por oleadas acotadas para mantener la RAM baja incluso con streams de varios GB.
- `src/pgb_pdf.c`: lectura zero-copy sobre `mmap`, soporte de tablas xref clásicas y streams `/Type /XRef` con indexado directo O(1) sobre los bytes crudos sin desempaquetar millones de entradas, caché LRU de `/ObjStm` e indexado paralelo de árboles `/Pages` degenerados cuando la profundidad supera un umbral.
- `src/pgb_ps.c`: compilador para funciones PostScript tipo 4 que ejecuta la pila simbólicamente hacia una representación SSA canónica (elimina `dup`, `exch`, `roll`, `copy`, `index` y normaliza operaciones equivalentes), repliega bloques condicionales repetidos en bucles reales, aplica detección exacta de ciclos de Brent en IEEE-754 sobre recurrencias puras y compila el bucle interno a código máquina nativo ARM64.
- `src/pgb_rast.c`: rasterizador de cobertura analítica exacta, integración de guiones sub-píxel por proporción de tinta, acumulación paralela por bandas para filamentos más finos que un píxel, modos de fusión ISO 32000 y fuente vectorial integrada sin dependencias.
- `src/pgb_mesh.c`: sombreados de malla Gouraud tipo 5 en streaming directo desde el descompresor paralelo por lotes de filas, rasterizados en franjas paralelas respetando el orden de pintado y con caché de sombreados para no recalcular mallas reutilizadas como máscara.
- `src/pgb_pattern.c`: evaluador DAG de patrones de mosaico tipo 1 con cálculo bottom-up del color medio ponderado por área y salto exacto de niveles cuando la vista completa cae dentro de una sola región de sub-patrón (para ampliaciones extremas como 10^20).
- `src/pgb_render.c`: intérprete de contenido en streaming, caché de Form XObjects por tamaño proyectado en pantalla y downsampling de imágenes gigantes por filtro de caja en NEON usando solo una fila acumuladora en caché L1.

## Compilación

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

El binario `build/pdfgobrrr` sigue el protocolo de `comun.h` de `pdf-arena`:

```sh
./build/pdfgobrrr documento.pdf 1000 salida 1
```

## Licencia

MIT.
