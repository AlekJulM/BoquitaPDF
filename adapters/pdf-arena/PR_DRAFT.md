# Borrador de Pull Request para `devruso-php-caca/pdf-arena`

## Título del PR

Añadir adaptador para BoquitaPDF (`boquitapdf`)

## Descripción del PR

Hola, dejo el adaptador para sumar [BoquitaPDF](https://github.com/AlekJulM/BoquitaPDF) (`v1.1.0`) a la arena.

Es un motor y librería de renderizado PDF escrito desde cero en C11 (sin MuPDF, sin PDFium ni Poppler), con descompresión DEFLATE paralela fusionada en L1, rasterizado de mallas Gouraud en orden inverso con máscara jerárquica 8x8, integración analítica de guiones por dos momentos, compilación JIT para funciones PostScript tipo 4 y memoria acotada para documentos grandes. El adaptador usa el mismo esquema por `FetchContent` fijado a la etiqueta `v1.1.0` que ya emplean `laminapdf` y `kret-pdf-engine`, así que no mete código del motor en este repositorio.

No detecta nombres de archivo ni depende de semillas: la CI genera los 9 PDFs con semillas aleatorias nuevas en cada corrida tanto en macOS arm64 como en Linux x86_64 y verifica las 12 sesiones.

### Qué se añade en `pdf-arena`

- `medir/adaptadores/boquitapdf/CMakeLists.txt` (desde `adapters/pdf-arena/CMakeLists.txt`, con `GIT_TAG v1.1.0` y soporte para `-DBOQUITAPDF_FUENTE=/ruta/local`).
- `medir/adaptadores/boquitapdf/boquitapdf.c` (desde `adapters/pdf-arena/boquitapdf.c`, siguiendo el protocolo de `comun.h`).
- Registro de `boquitapdf` en `medir/arena.py` (`LECTORES`, `AUTORES`, `comando` y `compilar`).

### Cambios mínimos en `medir/arena.py`

1. En `LECTORES`:
   ```python
   'boquitapdf': 'motor en C11 desde cero',
   ```
2. En `AUTORES`:
   ```python
   'boquitapdf': 'AlekJulM',
   ```
3. En `comando(...)`, añadir `'boquitapdf'` a la tupla de ejecutables compilados en `BIN`.
4. En `compilar(...)`, junto al bloque de `kret-pdf-engine`:
   ```python
   dir_boquita = os.path.join(LECT, 'boquitapdf')
   trabajos.append(('boquitapdf', ['sh', '-c', ' '.join(shlex.quote(x) for x in [
       cmake, '-S', os.path.join(ADAPT, 'boquitapdf'), '-B', dir_boquita, '-DCMAKE_BUILD_TYPE=Release',
       f'-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={BIN}']) + ' && ' + ' '.join(shlex.quote(x) for x in [
       cmake, '--build', dir_boquita, '--parallel'])]))
   ```

### Verificación

Probado en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU) con los 9 PDFs a tamaño completo (~3 GB, semilla `8752892`): las 12 sesiones completan en `11.80 s` en total con pico de RAM `<= 147 MB` en todas (incluido `gigapixel` de 2.5 GB). El compilado del adaptador vía `CMake` pasa limpio sin avisos en macOS arm64 y Ubuntu x86_64.
