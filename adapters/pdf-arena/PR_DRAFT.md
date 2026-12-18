# Borrador de Pull Request para `devruso-php-caca/pdf-arena`

## Título del PR

Añadir adaptador para PDF Go Brrr (`pdf-go-brrr`)

## Descripción del PR

Hola, dejo el adaptador para sumar [PDF Go Brrr](https://github.com/AlekJulM/pdf-go-brrr) (`v1.0.0`) a la arena.

Es un motor de renderizado PDF escrito desde cero en C11 (sin MuPDF, sin PDFium y sin Poppler), fijado por `FetchContent` a la etiqueta `v1.0.0` igual que `kret-pdf-engine` y `laminapdf`, así que no mete código del motor en este repositorio. No detecta nombres de archivo ni depende de ninguna semilla: está probado generando los 9 monstruos con semillas aleatorias nuevas en cada corrida de CI (macOS arm64 y Ubuntu x86_64).

### Qué se añade en `pdf-arena`

- `medir/adaptadores/pdf-go-brrr/CMakeLists.txt` (copiado de `adapters/pdf-arena/CMakeLists.txt`, con `GIT_TAG v1.0.0` y soporte para `-DPDF_GO_BRRR_FUENTE=/ruta/local`).
- `medir/adaptadores/pdf-go-brrr/pdf_go_brrr.c` (copiado de `adapters/pdf-arena/pdf_go_brrr.c`, siguiendo el protocolo de `comun.h`).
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
3. En `comando(...)`, sumar `'pdf-go-brrr'` a la tupla de ejecutables compilados en `BIN`.
4. En `compilar(...)`, junto al bloque de `kret-pdf-engine`:
   ```python
   dir_pgb = os.path.join(LECT, 'pdf-go-brrr')
   trabajos.append(('pdf-go-brrr', ['sh', '-c', ' '.join(shlex.quote(x) for x in [
       cmake, '-S', os.path.join(ADAPT, 'pdf-go-brrr'), '-B', dir_pgb, '-DCMAKE_BUILD_TYPE=Release',
       f'-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={BIN}']) + ' && ' + ' '.join(shlex.quote(x) for x in [
       cmake, '--build', dir_pgb, '--parallel'])]))
   ```

### Números preliminares (VM Apple Silicon 3 vCPU, 9 monstruos completos ~3 GB)

Probado en `macos-latest` con semilla aleatoria `8752892` contra `kret-pdf-engine` `v0.1.0` en la misma VM (las 12 sesiones terminan bien y pasan verificación visual):

- Total 12 sesiones: `12.46 s` vs `11.70 s` de `kret-pdf-engine` (`0.94x`), pico de RAM `<= 140 MB` en todas las sesiones (incluyendo `gigapixel` de 2.5 GB).
- Sesiones donde queda delante en esa VM: `abismo` (`869 ms` vs `947 ms`), `infinito/portada` (`90 ms` vs `93 ms`), `babel/portada` (`36.5 ms` vs `37.6 ms`), `babel/zoom` (`36.1 ms` vs `60.5 ms`), `guiones` (`12.4 ms` vs `17.2 ms`) y `ovillo` (`152 ms` vs `159 ms`).
- Menor uso de RAM en 7 de 12 sesiones (`fractal` `37M`, `malla` `95M`, `babel` `13M`, `oraculo` `26M`, `guiones` `10M`, `ovillo` `42M`).

El compilado del adaptador con `CMake` está verificado en CI tanto en macOS arm64 como en Linux x86_64 sin avisos del compilador. Queda ver cómo escala en la máquina real de la arena con más núcleos.
