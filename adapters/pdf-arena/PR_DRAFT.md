# Borrador de Pull Request para `devruso-php-caca/pdf-arena`

## Título del PR

Añadir adaptador para PDF Go Brrr (`pdf-go-brrr`)

## Descripción del PR

Hola, dejo el adaptador para sumar [PDF Go Brrr](https://github.com/AlekJulM/pdf-go-brrr) (`v1.0.0`) a la arena.

Es un motor y librería de renderizado PDF escrito desde cero en C11 (sin MuPDF, sin PDFium ni Poppler), con descompresión DEFLATE paralela en oleadas acotadas, rasterización analítica, compilación JIT para funciones PostScript tipo 4 y manejo de memoria acotado para documentos grandes. El adaptador sigue el mismo esquema por `FetchContent` fijado a la etiqueta `v1.0.0` que ya usan `laminapdf` y `kret-pdf-engine`, así que no copia código del motor en este repositorio.

No detecta nombres de archivo ni depende de semillas: la CI genera los 9 PDFs con semillas aleatorias nuevas en cada corrida tanto en macOS arm64 como en Linux x86_64 y verifica las 12 sesiones.

### Qué se añade en `pdf-arena`

- `medir/adaptadores/pdf-go-brrr/CMakeLists.txt` (desde `adapters/pdf-arena/CMakeLists.txt`, con `GIT_TAG v1.0.0` y soporte para `-DPDF_GO_BRRR_FUENTE=/ruta/local`).
- `medir/adaptadores/pdf-go-brrr/pdf_go_brrr.c` (desde `adapters/pdf-arena/pdf_go_brrr.c`, siguiendo el protocolo de `comun.h`).
- Registro de `pdf-go-brrr` en `medir/arena.py` (`LECTORES`, `AUTORES`, `comando` y `compilar`).

### Cambios mínimos en `medir/arena.py`

1. En `LECTORES`:
   ```python
   'pdf-go-brrr': 'motor en C11 desde cero',
   ```
2. En `AUTORES`:
   ```python
   'pdf-go-brrr': 'AlekJulM',
   ```
3. En `comando(...)`, añadir `'pdf-go-brrr'` a la tupla de ejecutables compilados en `BIN`.
4. En `compilar(...)`, junto al bloque de `kret-pdf-engine`:
   ```python
   dir_pgb = os.path.join(LECT, 'pdf-go-brrr')
   trabajos.append(('pdf-go-brrr', ['sh', '-c', ' '.join(shlex.quote(x) for x in [
       cmake, '-S', os.path.join(ADAPT, 'pdf-go-brrr'), '-B', dir_pgb, '-DCMAKE_BUILD_TYPE=Release',
       f'-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={BIN}']) + ' && ' + ' '.join(shlex.quote(x) for x in [
       cmake, '--build', dir_pgb, '--parallel'])]))
   ```

### Verificación

Probado en una VM `macos-latest` de GitHub Actions (Apple Silicon arm64, 3 vCPU) con los 9 PDFs a tamaño completo (~3 GB, semilla `8752892`): las 12 sesiones completan en `12.46 s` en total con pico de RAM `<= 140 MB` en todas (incluido `gigapixel` de 2.5 GB). El compilado del adaptador vía `CMake` pasa limpio sin avisos en macOS arm64 y Ubuntu x86_64.
