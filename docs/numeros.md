# Del decimal al doble

Todo número de un PDF llega como texto decimal: en el contenido, en los objetos, en las funciones, en los diccionarios de las fuentes y en el aspecto de los formularios. El motor lo convierte en el doble (binary64) más cercano. Si hay dos a la misma distancia, elige el par, el que acaba en bit cero. Vale para cualquier cantidad de cifras y para los exponentes, que la norma no admite pero que muchos programas escriben.

El lector está en [`pgb_number.c`](../src/pgb_number.c). La vía corta, que se copia dentro de los bucles que leen contenido, es `pgb_fast_parse_double` en [`pgb_internal.h`](../src/pgb_internal.h), y la de varios números a la vez es `words_numbers` en [`pgb_words.h`](../src/pgb_words.h). Ninguna usa funciones de la biblioteca de C, así que el idioma del sistema no interviene. Lo que el motor escribe para volver a leerlo, el dibujo de notas y campos, lleva siempre punto decimal.

## Qué se lee

`[signo] cifras [. [cifras]] [e [signo] cifras]`, con al menos una cifra antes del exponente. Se toma el prefijo más largo que encaja. Un `e` sin cifras detrás no forma parte del número. Los textos mal escritos se cortan donde se cortaban antes de este cambio.

Sean *D* el entero que forman todas las cifras, sin el punto, y *e* el exponente escrito menos las cifras que siguen al punto. El valor es *V* = *D* · 10^*e*. El signo se aplica al final y el redondeo es simétrico, de modo que basta con *V* ≥ 0. RN(*V*) es el doble más cercano, con los empates al par.

## Vía corta

**Si *D* ≤ 2^53 y |*e*| ≤ 22, una sola división o multiplicación da RN(*V*).**

*D* es un doble exacto. También lo es 10^*k* para *k* ≤ 22, porque 10^*k* = 2^*k* · 5^*k* y 5^22 < 2^53. IEEE 754 exige que el cociente o el producto de dos dobles sea el valor exacto redondeado una vez. Como los operandos no tienen error, ese valor exacto es *V*.

- Las versiones con vectores aceptan como mucho 15 cifras, y 10^15 < 2^53. Juntan las cifras con enteros y, al final, como *a* · 10^8 + *b* o *a* · 10^6 + *b*. Cada término y la suma son enteros menores que 2^53, exactos con o sin multiplicación y suma fundidas.
- Multiplicar por 0,1 en lugar de dividir entre 10 no sirve: 0,1 no es un doble y habría dos redondeos.
- Se supone el modo de redondeo por defecto y aritmética de 64 bits, la de SSE2 y NEON. Con `-ffast-math` el compilador podría cambiar la división por un producto, y el archivo no compila.

## Vía general

Solo usa enteros. Se guardan en `lead` las primeras 19 cifras desde la primera que no es cero (10^19 < 2^64) y se sube *e* en uno por cada cifra que queda fuera. `more` dice si alguna de esas no es cero. Entonces `lead` · 10^*e* ≤ *V* < (`lead` + 1) · 10^*e*, y la primera desigualdad es estricta justo cuando hay `more`.

Con *e* < −342, *V* < 10^19 · 10^−343 = 10^−324 < 2^−1075, la mitad del menor doble, y el más cercano es cero. Con *e* > 308, *V* ≥ 10^309 y no cabe. Queda *e* entre −342 y 308.

### El producto

Sea *t* = ⌊log₂ 5^*e*⌋. La tabla guarda *T* = ⌊5^*e* / 2^(*t*−63)⌋, los primeros 64 bits de 5^*e* sin redondear. Es exacta cuando 0 ≤ *e* ≤ 27, porque 5^27 < 2^63. En los demás casos se pierde una fracción τ con 0 < τ < 1.

Sea *m* = `lead` · 2^*z*, con *z* tal que 2^63 ≤ *m* < 2^64. El valor es *V* = *X* · 2^*s*, con *s* = *t* − 63 + *e* − *z* y

```text
X = (m + δ)(T + τ)      0 ≤ δ < 2^z, y δ = 0 si no hay `more`
P = m T                 128 bits, exacto
```

**P ≤ X < P + w · 2^64, con w = [T no es exacto] + 16 · [`more`]. Si w > 0, X > P.**

*X* − *P* = *m*τ + δ(*T* + τ). El primer sumando es menor que 2^64 y falta si *T* es exacto. El segundo es menor que 2^*z* · 2^64. Con `more` hay 19 cifras, `lead` ≥ 10^18 > 2^59 y *z* ≤ 4. Si τ > 0 o δ > 0, la diferencia es positiva.

### La mitad de la última cifra

*P* ≥ 2^126. Sea *c* (126 o 127) el lugar de su primer bit y *h* = máx(*c* − 53, −1075 − *s*). Llamo *U* a 2^*h*. En valor, *U* es la mitad de la separación entre dobles en esa zona: 2^(*c*+*s*−53) entre los normales y 2^−1075 entre los subnormales. Los dobles y los puntos medios cercanos son múltiplos de *U*, así que RN(*V*) solo depende de dos datos:

- *a* = ⌊*X* / *U*⌋
- si *X* está por encima de *aU* o justo ahí

Con ellos, el resultado en unidades de la última cifra es ⌊*a*/2⌋, más uno si *a* es impar y además *X* > *aU* o ⌊*a*/2⌋ es impar. Esto último es el empate al par.

Si *h* > 127, *X* < 2^128 ≤ *U* y *V* < 2^−1075: el resultado es cero. En otro caso *h* ≥ 73, es decir, *U* ≥ 512 · 2^64 > *w* · 2^64. Por tanto, entre *P* y *P* + *w* · 2^64 hay como mucho un múltiplo de *U*, que es *B* = (⌊*P*/*U*⌋ + 1) *U*. Hay tres casos:

1. *w* = 0. *X* = *P* y los dos datos se leen de *P*. Aquí se resuelven también los empates de enteros grandes, como 9007199254740993.
2. *P* + *w* · 2^64 ≤ *B*. *P* < *X* < *B*, de modo que *a* = ⌊*P*/*U*⌋ y *X* está por encima. El código lo comprueba con la palabra alta de *P*, que es una condición algo más estricta: puede enviar un caso fácil al tercero, pero no al revés.
3. En otro caso hay que saber si *X* es menor, igual o mayor que *B*. Se comparan los dos números exactos.

Si *X* pasa a la siguiente potencia de dos, *a* = 2^54 y queda a menos de *U* de ella, menos de la mitad de la distancia al punto medio siguiente. Sale esa potencia, que es lo correcto. En los bits del doble no hay que tratarlo aparte: la mantisa se suma al exponente y el acarreo lo aumenta. Lo mismo ocurre entre el mayor subnormal y el menor normal.

### La comparación exacta

*B* vale *b* · 2^*k*, con *b* ≤ 2^54 y *k* ≥ −1075. Se compara *D'* · 5^*e'* · 2^*e'* con *b* · 2^*k*. Las potencias negativas de cinco y de dos pasan al otro lado y quedan dos enteros.

**Bastan 779 cifras.** *B* tiene como mucho 768 cifras significativas: si *k* < 0, es *b* · 5^−*k* / 10^−*k*, y 2^54 · 5^1075 < 10^768; si *k* ≥ 0, es un entero menor que 10^328. Sean *D'* las primeras 779 cifras y 10^*j* el valor de la última. Si *B* no es menor que la potencia de diez de la primera cifra de *V*, es múltiplo de 10^*j*, luego o bien *D'* · 10^*j* ≥ *B*, o bien *D'* · 10^*j* ≤ *B* − 10^*j*. Lo que falta de *V* es menor que 10^*j*. En el primer caso *V* ≥ *B*, con igualdad solo si *D'* · 10^*j* = *B* y todo lo que falta son ceros. En el segundo, *V* < *B*. Y si *B* es menor que esa potencia de diez, *D'* · 10^*j* > *B*.

**Los enteros caben.** *D'* < 10^779 < 2^2588. El exponente menor es −342 − 760 = −1102, y *b* · 5^1102 < 2^2614. Los dos lados casi coinciden, porque *X* y *B* distan menos de 17 · 2^64 y *X* ≥ 2^126. Al igualar potencias de dos, ninguno pasa de 2^2615: 41 palabras de 64 bits. Hay sitio para 44, en la pila, y las operaciones no escriben más allá.

## Lo que no cabe en un doble

Un número mayor que todos los dobles da el mayor de ellos, 1,797…e308, con su signo. Uno menor que la mitad del menor da cero, con su signo.

- Es lo que resulta de pedir el doble finito más cercano.
- Un infinito multiplicado por cero deja de ser un número. Una matriz `[1 0 0 1 1e400 0]` estropearía también las coordenadas que no usan ese término. Con el mayor doble el resto de la página se dibuja.
- El anexo C de la norma pone el límite de los reales en ±3,403 · 10^38, así que ningún documento válido llega ahí.

Antes, `0e999` daba 0 · ∞, que no es un número, y desaparecía lo que se dibujaba con él. Ahora es cero.

Un lado de la página fuera de los reales de la norma, o un `UserUnit` así, se sustituye por el valor por defecto, y solo ese lado. Antes ocurría con los que daban infinito. En los operadores de enteros de las funciones, lo que no cabe en 64 bits es el mismo valor en todos los procesadores.

La suma de dos números que no caben no se puede recuperar: `-1e400 0 2e400 9 re` acaba en cero y no en 1e400.

## Coste

La vía corta no cambia. En la general cada cifra se lee una vez, dos si hay más de 19 y tres en la comparación. Las operaciones con enteros grandes están acotadas por 41 grupos de cifras y 41 palabras. No se reserva memoria, salvo para reales de una fuente de más de 32 cifras, en proporción a su tamaño. El exponente se acumula en 64 bits y deja de crecer en 10^18, más que las cifras de cualquier archivo, de modo que `0,`(un millón de ceros)`1e1000001` es 1.

En los 45,6 millones de números de los contenidos de 700 documentos hay 162 de más de 15 cifras.

Nanosegundos por número en el lector general, en un x86-64 con AVX2:

| Texto | Antes | Ahora |
| --- | ---: | ---: |
| `123.45` | 9,3 | 8,7 |
| 15 cifras | 17,0 | 13,5 |
| 17 cifras | 28,1 | 21,4 |
| 19 cifras y punto | 25,3 | 35,7 |
| `1e23` | 18,7 | 11,9 |
| 100 cifras | 102 | 209 |
| 800 cifras, junto a un punto medio | 566 | 3759 |

El peor caso medido son 7 ns por byte. Diez megas de los números más costosos se leen en 90 ms, frente a 30 ms de números corrientes, con la misma memoria. En 1273 documentos reales no cambia ningún píxel, y la suma de tiempos de 200 de ellos es la misma.

## Comprobación

[`tests/decimals.py`](../tests/decimals.py) calcula lo que debe salir con enteros de Python, sin usar el lector de ninguna biblioteca, y [`tests/decimals.c`](../tests/decimals.c) lo compara, bit a bit y en bytes consumidos, con el lector general, la vía corta, el de varios a la vez, el de objetos y el de las fuentes. Incluye:

- los puntos medios exactos de dobles normales, subnormales, potencias de dos y extremos, y sus vecinos en la última cifra y a 1, 30, 900 y 3000 cifras de distancia;
- para cada exponente, los enteros de hasta 19 cifras que más se acercan a un punto medio, obtenidos por fracciones continuas;
- números de hasta 200.000 cifras y exponentes de otras tantas;
- textos al azar hechos de aquello de lo que se hacen los números, bien y mal escritos.

`--table` escribe la tabla y la prueba verifica que es la misma, junto con la fórmula de *t*, para los 651 exponentes. [`tests/extremes.py`](../tests/extremes.py) pone números fuera de rango en cada operador y comprueba que lo que sigue se dibuja.
