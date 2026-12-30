# Miles de formas que se cruzan

Un trazado con miles de formas que se cruzan por toda la página se dibujaba por líneas de muestreo. Con pocas líneas se pierden las
formas más finas que un píxel, y con muchas se tarda segundos. `src/pgb_union.c` mide lo que cubren juntas sin líneas.

## De un trazado a tiras

1. **Bucles.** El contorno se corta cada vez que vuelve a un punto por el que ya pasó. Recorrer los bucles uno a uno suma el mismo número
   de vueltas que recorrer el contorno entero, así que el relleno no cambia. Los puentes de ida y vuelta desaparecen solos.
2. **Convexos del mismo sentido.** Con la regla de vueltas distintas de cero, lo que llenan es su unión. Cada uno se parte en tiras entre
   dos rectas.
3. **Los demás** (huecos, figuras cóncavas, estrellas) se barren por alturas y dan también tiras. Si alrededor de algún punto las vueltas
   salen del sentido contrario, la unión no vale y el trazado se dibuja como antes.

## Pocas: sin error

El área de la unión dentro de un píxel es la integral de `(x dy - y dx) / 2` por su contorno: de cada lado cuenta solo la parte que no
tapa ninguna otra tira. Cuando dos lados coinciden, cuenta el de la primera si van en el mismo sentido y ninguno si van en sentido
contrario, que es lo que quita la costura entre dos formas pegadas.

## Cientos de miles: por direcciones

Las tiras de casi la misma dirección dependen unas de otras, porque van una al lado de otra o una encima de otra. En un cuadro de diez
píxeles, ordenadas por pendiente quedan también ordenadas por posición, y lo que cubren se suma exactamente. Las de direcciones
distintas se cruzan por todo el píxel, y lo que dejan libre se multiplica.

Multiplicar solo vale si están al azar. Por eso:

- Lo que mide más de medio píxel de ancho, lo que comparte un lado con la forma anterior y las paralelas que juntas llenan parte de un
  píxel se resuelven sin error.
- En cada bloque de 40 píxeles se mide sin error lo cubierto a lo largo de una recta. Si no coincide con sus píxeles se prueba con otras
  tres, por si una forma va a lo largo de la recta. Si ninguna coincide, el trazado se dibuja como antes.

`tests/union.c` lo compara con dibujos al azar medidos línea a línea: barras pegadas, tramas cruzadas, huecos, agujas, un solo contorno con
puentes, estrellas, mallas y abanicos. El peor píxel de los exactos difiere 0.005, que es el error de la propia medida.

## Resultados

Dibujos hechos para esta medida, a 1000 píxeles y con cuatro hilos, contra la solución exacta. El error es la raíz del error cuadrático
medio, de 0 a 255; redondear a 8 bits ya da cerca de 0.25.

| Dibujo | Antes | Ahora |
| --- | ---: | ---: |
| 333 333 agujas de direcciones al azar | 4.17 en 2.67 s | 0.38 en 0.82 s |
| 333 333 agujas en familias | 0.99 en 2.74 s | 0.25 en 0.83 s |
| Las mismas, ampliadas ocho veces | 5.42 en 1.33 s | 0.43 en 0.19 s |
| 5 555 agujas en familias | 2.47 en 9.00 s | 0.24 en 0.29 s |
| 60 000 formas más anchas | 11.33 en 0.78 s | 1.02 en 0.86 s |
| 4 000 de 1.5 píxeles de ancho | 0.24 en 1.93 s | 0.24 en 0.22 s |
| 20 000 de 6 píxeles de ancho | 0.01 en 0.42 s | 0.01 en 0.06 s |

De 1273 documentos reales cambian tres, un nivel como mucho.
