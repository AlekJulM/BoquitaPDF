# Rellenar y trazar una figura

`B` rellena un trazado y después traza su contorno. Si los dos colores son el mismo, lo que se ve es una sola figura: la unión del
trazado y de su trazo. Pintar una cosa sobre la otra no da eso. En un píxel del borde que las dos cubren en parte, el fondo se
mezcla dos veces y queda una línea más clara. Además se recorren todos los bordes dos veces. Es lo que hacen los programas de
oficina para fingir una negrita, así que pasa en páginas enteras de texto.

## Una sola figura

`pgb_path_grow` (`src/pgb_rast.c`) devuelve la unión como un solo contorno:

- **Si el trazado da vueltas en un solo sentido**, basta con su contorno desplazado media anchura hacia fuera.
- **Si es abierto o sus esquinas van cortadas**, son el trazado y el trazo entero, que se amontonan sin restarse.
- **Si se cruza a sí mismo**, el relleno sigue su propia regla y el trazo la suya. Las vueltas del trazo cuentan 2^14 cada una, y así
  las dos cuentas viajan en el mismo entero sin mezclarse.

Un contorno que nunca rodea un punto al revés cubre en cada píxel la suma de sus áreas con signo, hasta el píxel entero. Solo falla
donde una parte del píxel está fuera y otra tiene dos vueltas o más, y esos pocos píxeles se vuelven a dibujar con su contorno
exacto (`src/pgb_piled.inc`).

## Las curvas no tienen esquinas

Una curva se dibuja con cuerdas, y al trazarla cada unión de dos cuerdas parecía una esquina. Con plumas anchas en curvas cerradas
faltaban trozos o salían picos. Cada trazado guarda ahora por dónde gira una curva y con qué dirección empieza y acaba, cuando no
es la de su cuerda (`flatten_curve`). El trazo es redondo en los giros, y sale y llega como la curva.

Lo que sigue a `h` o a `re` sin un `m` empieza otra figura en el punto donde se cerró la anterior, como dice la norma (8.5.2.1).

## Comprobación

`tests/both.py` dibuja 100 figuras al azar y las compara con la misma página a ocho veces su tamaño, con los dos colores casi iguales
para que allí se pinten por separado. Diferencia en los píxeles del borde, de 0 a 255:

| | Antes | Ahora |
| --- | ---: | ---: |
| Media | 3.43 | 0.60 |
| Peor píxel | 146 | 9 |

`tests/rules.py` comprueba lo que sigue a `h` y a `re`. La salida es la misma con cualquier número de hilos.

Una página con todo su texto en negrita fingida, a 4000 píxeles, pasa de 785 a 205 ms con un hilo y de 240 a 60 ms con cuatro. En
documentos reales, medidos contra ellos mismos a ocho veces su tamaño (1127 a 400 píxeles), mejoran 22 y empeoran 3, ninguno más de
0.001. Los que más ganan son `issue4402_reduced.pdf` (de 1.115 a 0.058) e `issue18297.pdf` (de 0.171 a 0.020).
