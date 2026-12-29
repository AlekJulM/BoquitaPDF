# Bandas en BoquitaPDF

Esta integración parte de [v5-wip en 7aca473](https://github.com/AlekJulM/BoquitaPDF/commit/7aca473f1a2682357558379a1cd95159721f5670). Mantiene la API pública y el formato de salida. La decisión de conservar geometría, compilar una transferencia o usar el rasterizador general depende de los operadores, la superficie y el estado gráfico. El motor no necesita conocer el documento de antemano.

## Dos mitades bastan para distinguir los modelos

Sobre blanco, se pinta de rojo la mitad izquierda de un píxel. Si el azul cubre esa misma mitad, el resultado redondeado es RGB (128, 128, 255). Si cubre la mitad derecha, es (128, 0, 128). En ambos casos las dos coberturas individuales son 1/2. Una vez descartada la posición, aumentar la precisión del promedio no permite distinguirlos.

La misma construcción con *m* subintervalos independientes requiere conservar al menos *m* bits en el peor caso para responder a cualquier pintura posterior sin releer. Cada intervalo se pinta blanco o negro. Para leer uno se cubren los demás de gris 1/2. Las medias posibles son 1/2 ± 1/(2*m*), a lados opuestos del umbral de cuantización de 8 bits. Dos historias distintas admiten una continuación que las distingue. La cota presupone una geometría capaz de representar esas divisiones y aritmética exacta. Incluye cualquier lista auxiliar.

### Composición antes de la integración

[`pgb_field.inc`](../src/pgb_field.inc) registra rectángulos alineados en coordenadas de dispositivo. Cada pintura de color premultiplicado *b* actúa sobre el fondo *z* mediante

```text
T_b(z) = b + (1 − b.a) z
T_c(T_b(z)) = T_{c + (1 − c.a)b}(z)
```

Se mantiene el orden del PDF. Dos pinturas contiguas con igual soporte pueden fusionarse en un registro de cuatro coordenadas y cuatro componentes en doble precisión. Para soportes distintos se ordenan los extremos en X y se parte Y en franjas donde las alturas activas son constantes. Las hojas del árbol de composición se ordenan por posición en el programa. Entrar activa la pintura y salir la sustituye por la identidad. Los eventos con la misma abscisa se procesan juntos.

Para un salto Δ en `x = k + f`, con altura *h* y `0 ≤ f < 1`, el aporte a la columna *k* es `(1 − f) h Δ` y a las siguientes es `h Δ`. Basta sumar `(1 − f) h Δ` en la posición *k* y `f h Δ` en *k + 1* de un vector de diferencias. Una suma de prefijos integra la fila. Como el fondo entrante se considera constante en cada píxel y la acción es afín, se puede aplicar el campo integrado una sola vez sobre ese fondo.

- Para *n* capas sobre el mismo rectángulo y *P* píxeles afectados, el trabajo es O(*n* + *P*) con estado geométrico constante. Leer los operadores y materializar una salida densa de ese tamaño exige ese orden de trabajo en el peor caso.
- Con *S* franjas de barrido, ancho *W* y un número acotado de trabajadores, una cota es O(*n* log *n* + *S* (*n* log *n* + *W*) + *P*). En geometría arbitraria *S* puede crecer linealmente con *n*. Ocho intervalos Y distintos dan a lo sumo 16 extremos y un número acotado de franjas, incluidas las filas cortadas.
- Hasta 256 registros se admite cualquier distribución de alturas. Solo se extiende el lote a 65.536 registros si conserva como máximo ocho intervalos Y. Los lotes largos usan un árbol compartido en ejecución serial. Cada rectángulo ocupa 64 bytes en la compilación medida. Además hay eventos, árbol y, si hace falta, una fila de 32 × *W* bytes por tarea. El plan evalúa el área antes de activar trabajadores.
- El campo opera sobre el lienzo de página de hasta 16.384 por eje, sin máscara, grupo activo ni recorte y con mezcla Normal. Al cambiar de dominio se respeta el orden de las operaciones aplazadas. El intérprete paralelo deja los cuadriláteros para la misma prueba geométrica que ejecuta el intérprete secuencial, incluso si caben en un píxel.
- El cálculo de área es exacto sobre los reales. La implementación recibe coordenadas y colores del intérprete, usa doble precisión y redondea al materializar. Una barrera de estado o de capacidad puede perder correlaciones entre lotes. Una reserva imprescindible que falla al materializar marca la página como fallida.

### Transferencias de bytes

En el compositor diferido se conserva el redondeo de cada capa. Para un canal premultiplicado `0 ≤ s ≤ a ≤ 255`, la operación sobre el byte de entrada *x* es

```text
F(x) = s + x − floor((a x + 127) / 255)
```

Los incrementos entre entradas adyacentes valen cero o uno. La propiedad se conserva al componer. [El mapa](../src/pgb_rank.h) guarda los extremos y los 255 incrementos por canal. Cada composición solo puede borrar incrementos, a lo sumo 1.020 por historia RGBA. Con el rectángulo, la estructura mide 152 bytes en la plataforma probada. La igualdad de los extremos demuestra independencia de cualquier fondo de bytes.

[El compilador de tiras](../src/pgb_over.inc) limita la partición, comparte sufijos y decide antes de escribir si puede sustituir la ejecución habitual. El descarte de un prefijo exige independencia en toda la tira. El mecanismo conserva las reglas del compositor de bytes en su dominio. El campo continuo sigue la integral del color en otro dominio.

## Compatibilidad y límites de las demás rutas

- **Transparencia.** Un grupo de exclusión (*knockout*) necesita la forma *F* del hijo además de su alfa *A*. La contribución previa se multiplica por `1 − F`. La demanda se propaga a través de grupos aislados. Al salir directamente sobre la página se omite el plano de forma acumulada que nadie consultará. Se acotan el almacenamiento simultáneo y el trabajo adicional. Agotar la cuota de forma produce un error de página.
- **Formularios.** [El índice de recursos](../src/pgb_reach.inc) preserva orden de visita, ciclos, profundidad 24 y presupuesto de 64 visitas. Ante una dependencia no demostrada se retoma la búsqueda general. [El reconocimiento de soporte](../src/pgb_support.inc) admite un lenguaje reducido de trazados y transformaciones. Solo omite una pintura repetida si la siguiente cubre el mismo soporte con opacidad completa. Se conserva la distinción de presentaciones de la caché de la rama de partida.
- **Patrones.** La envolvente de vértices y puntos de control limita las traslaciones que pueden contribuir. Se preservan el origen de muestreo, los vecinos de las costuras y la cuota de la rama. Se permite un período coloreado autocontenido por página de hasta 262.144 píxeles RGBA8.
- **Imágenes.** Una retícula uniforme de paso entero *g* representa exactamente muestras constantes por celda si *g* divide la dimensión y todas las posiciones de cambio en todas las filas o columnas. El máximo paso es su MCD. Se mantiene la ruta general hasta un millón por eje, incluidas imágenes irregulares e interpoladas. Superado ese límite solo se acepta el caso demostrado, de gris o RGB de 8 bits, sin máscaras ni interpolación, con hasta 16 MiB de muestras y filtros acotados. El intento usa un presupuesto por página.
- **Un bit.** [El integrador binario](../src/pgb_binary.inc) combina directamente ocho contadores por palabra, con bordes ponderados y acumulaciones interiores acotadas. La comprobación de dimensiones, longitud y geometría precede a la escritura. Con colocación entera, los pesos se expresan en unidades enteras de la retícula de origen.
- **Códecs.** JBIG2 indexa los identificadores canónicos de Huffman por longitud y rango. JPEG 2000 conserva la precisión durante la inversión y compacta componentes finales de ocho bits sin signo. Para bloques de hasta 4.096 muestras y lados de hasta 1.024, el máximo con borde es `(1024 + 2) × (4 + 2)`. Los indicadores de nivel 1 pasan de 135.432 a 12.312 bytes por trabajador. El reparto de bloques usa un contador atómico.
- **Recuperación.** En la primera pasada de reconstrucción de referencias se registra cada cabecera. Tras registrarla, el diccionario de un objeto solo se consulta para reconocer un flujo. Un cursor monótono busca la siguiente aparición literal de `stream`. Su ausencia permite omitir ese análisis. Una coincidencia dentro de otra palabra o una cadena solo obliga a usar el analizador habitual. El escaneo de cabeceras y tráileres continúa hasta el final y la búsqueda adicional es lineal.

## Cómo verificar

La compilación habitual sigue sin requerir Python. Para las pruebas opcionales se necesitan Python 3 y NumPy. Desde la raíz del repositorio en Linux o macOS se puede ejecutar lo siguiente.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBOQUITA_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3 tests/coverage.py build/boquitapdf
python3 tests/threads.py build/boquitapdf 30 74219
python3 tests/broken.py build/boquitapdf 300
```

Para repetir CTest y las entradas dañadas con Clang se puede configurar un segundo directorio.

```sh
cmake -S . -B san -DCMAKE_C_COMPILER=clang -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBOQUITA_BUILD_TESTS=ON \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined,float-cast-overflow -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build san --parallel
ctest --test-dir san --output-on-failure
python3 tests/broken.py san/boquitapdf 300
```

## Evidencia de integración

La validación local se hizo en Windows x64 con un Ryzen 7 7735HS, LLVM-MinGW Clang, CMake y una capa externa para las llamadas POSIX del proyecto. La base y la integración usaron los mismos ajustes de Release. La capa de compatibilidad no se distribuye como parte de la biblioteca. Los resultados describen estas ejecuciones locales.

| Comprobación | Resultado |
| --- | --- |
| CTest, Release y compilación instrumentada | 4 de 4 en cada configuración |
| Transferencias | 8.421.376 ternas, 1.000 historias sobre las 256 entradas y 750 tiras. Se compilaron 392 tiras y 358 volvieron al compositor general sin escrituras parciales |
| Símbolos JBIG2 | 72.000 consultas coinciden en valor, posición de lectura y fin de datos |
| Áreas binarias | 394.191 píxeles de 128 colocaciones coinciden con el cálculo entero. Se rechazaron los 128 búferes incompletos |
| Formularios | 960 consultas comparadas con el recorrido recursivo. Aislamiento, exclusión, mezcla no normal y tipos inesperados devolvieron el control a la ruta general |
| CLI en CTest | 27 páginas de área exacta y 3 casos de formularios con 1 y 8 hilos, 3 imágenes alargadas y una reconstrucción sin tabla de referencias |
| Pruebas del repositorio | 295 controles de cobertura, 22 pares equivalentes, 58 reglas, 18 textos diminutos, 21 recortes anidados, 72 trazos gruesos y 30 páginas multihilo sin fallos. También pasaron las costuras y la autoprueba del árbol de páginas |
| Lector numérico | 20.000.000 de entradas sin divergencias |
| Archivos dañados y extremos | 421 de 421 en Release y 421 de 421 con ASan, UBSan y comprobación de conversiones de coma flotante a enteros |

Las pruebas de investigación adicionales obtuvieron 64 de 64 páginas diádicas y 16 de 16 escenas de 257 a 4.096 pinturas exactas con 1 y 8 hilos. Las continuaciones recuperaron los 120 bits consultados. Los 60 grupos de exclusión estuvieron dentro de un nivel por canal en los dos puntos de observación. Se verificaron 18 casos de formularios y 24 retículas ampliadas, además de cuatro retornos a la ruta de la rama.

Durante la integración se detectaron dos tiempos de espera bajo ASan. La reconstrucción de una matriz dañada superaba el límite de 30 s también en 7aca473. La búsqueda monótona de flujos evitó el análisis redundante. En otra ejecución con varias suites simultáneas, una capa autorreferente superó ese límite. Terminó en 8,47 s por separado. La serie final se ejecutó sin otras suites en paralelo, con el mismo límite y tres procesos de prueba. Se completaron además 16 renderizados instrumentados sin diagnóstico. La ejecución aislada no garantiza tiempos máximos bajo carga.

### Comparación de imágenes

Se compararon 1.066 PPM completos a ocho hilos con la base y con Bandas antes de la integración. Para las 524 entradas con criterio automático se usaron las funciones de [PDF Arena en 9dc7db1](https://github.com/devruso-php-caca/pdf-arena/tree/9dc7db15a851879f9152c320dd5fbaf96cc59aaf) y la semilla 72838195. Se aplicaron los criterios de imagen, sin reproducir el entorno de competición.

| Colección | Cantidad | PPM distintos de la base | PPM distintos del prototipo |
| --- | ---: | ---: | ---: |
| Conformidad | 124 | 5 | 0 |
| Páginas corrientes | 400 | 12 | 1 |
| Primeras páginas de PDF.js | 192 | 8 | 0 |
| Pergamino | 50 | 50 | 0 |
| Escenas mixtas a tres tamaños | 300 | 270 | 26 |

Se cumplieron los 524 umbrales. El error medido bajó en seis casos y permaneció igual en 518. En la base fallaba una página corriente, cuya discrepancia pasó de 0,06487 a 0 con umbral 0,045. La única página corriente distinta del prototipo coincide byte a byte con la base. Las 300 escenas mixtas coinciden entre 1 y 8 hilos. En las 26 que cambian frente al prototipo la diferencia máxima es un nivel por canal. El último ajuste de planificación reprodujo los 1.066 PPM de la integración anterior a ese ajuste.

Las otras 542 salidas carecen de un criterio general de corrección. Se compararon las ocho páginas públicas que cambiaron frente a la base con Poppler a cuatro veces cada dimensión y reducción por área. El error absoluto medio mejoró en tres y aumentó en cinco. Siete cambiaron como máximo un nivel por canal. En la restante el máximo fue 54 y el error medio se redujo. Esta referencia independiente ayuda a localizar cambios, pero no prueba superioridad universal de fidelidad.

### Tiempo y memoria

Se lanzaron procesos independientes con ocho hilos en orden pseudoaleatorio, sin vaciar la caché del sistema. Para las 96 primeras páginas de la muestra de [PDF.js](https://github.com/mozilla/pdf.js/tree/fee7cd0a70f98f3b3daed070ea6a3e16596b842d/test/pdfs), lado de 768 píxeles, se hicieron tres rondas. La tabla usa la mediana de las sumas de tiempo por ronda. Los máximos de memoria son la mediana de los máximos por ronda y el valor típico es la mediana de las medianas por documento.

| Medida | 7aca473 | Integración | Prototipo Bandas |
| --- | ---: | ---: | ---: |
| Renderizado de las 96 páginas (ms) | 934,93 | 933,58 | 925,31 |
| Tiempo de pared, apertura y escritura incluidas (ms) | 4 054,58 | 4 863,82 | 4 022,19 |
| Pico residente típico (MiB) | 8,10 | 8,13 | 8,22 |
| Pico residente máximo (MiB) | 40,55 | 31,90 | 31,89 |
| Compromiso típico por proceso (MiB) | 4,47 | 4,52 | 11,79 |
| Compromiso máximo por proceso (MiB) | 50,59 | 35,76 | 34,36 |

La integración fue más rápida en 47 de 96 documentos frente a 7aca473 y en 54 frente al prototipo según las medianas por documento. Los contadores de Windows fueron PeakWorkingSetSize y PeakPagefileUsage. El primero incluye código y páginas mapeadas. El segundo refleja memoria comprometida. Las variaciones pequeñas pueden depender de la carga de la máquina.

El tiempo de pared incluye lanzamiento, trabajo del motor, escritura del PPM y cierre del proceso. Al restar los tiempos de apertura y renderizado declarados por la CLI, el resto superó un segundo en 3 de las 288 ejecuciones integradas, en 0 de la base y en 1 del prototipo. Se conservaron todas las observaciones. Los contadores disponibles no distinguen qué parte del resto corresponde al sistema operativo o a la escritura.

Como control de sensibilidad, la suma de las medianas de pared por documento fue 3 773,52 ms en la base y 3 748,96 ms en la integración. En una segunda serie de tres rondas con solo estos dos lectores, las medianas de las sumas fueron 942,00 y 912,88 ms de renderizado, y 4 921,15 y 4 881,60 ms de pared, en ese orden. Se obtuvieron los mismos píxeles que en la primera serie. Los resultados no establecen una aceleración general en documentos ordinarios.

En los 19 casos adicionales se midió la mediana de cinco ejecuciones por lector, en milisegundos de página. Las escenas sintéticas se renderizaron a 1.024 píxeles, las páginas de PDF.js a 768, JBIG2 a 992 y la página 23 de Pergamino a 1.008.

| Caso | 7aca473 | Integración | Prototipo Bandas |
| --- | ---: | ---: | ---: |
| CCITT | 14,84 | 7,69 | 7,91 |
| Rectángulos con recorte | 6,54 | 7,04 | 6,55 |
| 2.048 capas | 428,94 | 2,33 | 2,73 |
| 32 capas | 12,98 | 1,82 | 1,76 |
| 512 capas | 119,39 | 1,61 | 2,29 |
| 8 capas | 4,55 | 3,11 | 3,38 |
| Bordes fraccionarios | 18,90 | 5,96 | 5,93 |
| 128 capas completas | 33,88 | 1,37 | 1,76 |
| Capas sobre imagen | 42,26 | 4,07 | 4,24 |
| PDF.js issue5481 | 96,31 | 61,48 | 62,24 |
| PDF.js issue6961 | 1 119,17 | 31,48 | 29,61 |
| JBIG2 Huffman | 14 143,54 | 128,77 | 130,07 |
| 4.096 franjas | 355,70 | 17,22 | 16,27 |
| Opacos | 5,04 | 3,01 | 3,13 |
| Pergamino | 8,89 | 8,73 | 7,91 |
| Rectángulos escalonados | 23,84 | 4,55 | 4,40 |
| 128 franjas | 16,04 | 5,49 | 5,59 |
| 1.800 marcas pequeñas | 4,86 | 9,15 | 10,20 |
| Texto | 12,47 | 12,17 | 12,21 |

Frente a la base hubo dos regresiones en esta serie, la escena con recorte y la de 1.800 marcas pequeñas. Esta última también fue la única de las 19 cuyas muestras de salida cambiaron frente al prototipo, tras conservar los rectángulos subpíxel hasta la integración. Las cinco repeticiones de cada lector produjeron salidas estables en los 19 casos.

La velocidad depende de la geometría y las barreras de materialización. Las marcas pequeñas y dispersas pueden pagar más por ordenar los eventos que por pintar directamente. Las pruebas no cubren todas las fuentes, combinaciones de transparencias, agotamientos de memoria ni carreras de datos. No son una auditoría de seguridad ni una medición oficial de Arena.
