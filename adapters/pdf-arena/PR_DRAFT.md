# Borrador de Pull Request para `devruso-php-caca/pdf-arena`

## Título

Actualizar adaptador de BoquitaPDF a v3.2.0

## Cambio

Una línea, en `medir/adaptadores/boquitapdf/CMakeLists.txt`: `BOQUITAPDF_REF` pasa de `v3.0.0` a `v3.2.0`. La ficha, el protocolo y la receta de `compilar()` no cambian.

## Descripción

Sube [BoquitaPDF](https://github.com/AlekJulM/BoquitaPDF) de `v3.0.0` a `v3.2.0`. El motor sigue siendo C11 desde cero, sin MuPDF, PDFium ni Poppler, y no reconoce ficheros, semillas ni escrituras.

Lo que cambia al dibujar:

- Texto pequeño, trazos finos, curvas y nubes de puntos, por área cubierta.
- Grupos, máscaras, recortes, formularios y patrones según ISO 32000-1; más fuentes, espacios de color y filtros de imagen.
- Funciones de tipo 4 compiladas y evaluadas por columnas, para cualquier programa.
- Un formulario que se repite en muchas páginas se guarda dibujado, si nada de lo que hereda cambia.
- Ficheros dañados: índices rotos, bucles, longitudes falsas y flujos cortados.

Medido en un contenedor Linux x86_64 de 4 núcleos, con los arneses de la arena:

| | Resultado |
| :--- | :--- |
| Monstruos (semilla 82905655, tamaño completo) | 16 de 16 sesiones |
| Conformidad | 68 de 68 |
| Estabilidad, con ASan y UBSan | 41 de 41, y 150 de 150 ficheros de fuzzing |
| PDFs reales | 812 de 816 |
| Páginas corrientes (semilla 657764918) | 96 de 96 |

No hay tiempos de un M1 Pro: los que cuentan son los de tu ronda.
