# Figuras y tablas para la memoria (parte 6)

Se generan con `python3 herramientas/figuras.py`, que lee los registros listados en
`herramientas/figuras_config.json`. Cada figura sale en PNG (300 ppp) y en PDF (vectorial,
mejor para la memoria). Para regenerarlas tras una evaluación nueva, se añade la carpeta en
`figuras_config.json` y se vuelve a ejecutar el script.

## Pies de figura propuestos

**Figura 1. Curvas de aprendizaje.** Duración de los episodios de entrenamiento (a) y
porcentaje de episodios completados sin intervención (b), en media móvil de 20 episodios,
para las tres series de entrenamiento con SAC (semilla 2026). Las líneas discontinuas
marcan la duración máxima del episodio: 60 s en v1 y v2, y 120 s desde v3. La línea
punteada marca el inicio del ajuste fino (v4), en el que la parada operativa por carril
pasa de 2 s a 4 s. En (b), "completado" significa llegar al límite de tiempo de cada
versión, así que v1 y v2 (60 s) no se comparan directamente con v3 y v4 (120 s).

**Figura 2. Motivos de fin de los episodios de entrenamiento**, por bloques de 50
episodios. En v1 domina "guía lejos": sin un término de recompensa que premie acercarse, el
agente se queda atrás. En v2 domina "carril perdido": el guía, que es blanco, tapa las
líneas a la distancia de seguimiento. En v3 y v4 crecen los episodios completados, que
llegan al 76 % en el bloque 301–350.

**Figura 3. Evaluación determinista** (sin ruido de exploración) en recorridos de 120 s
con el protocolo del anexo B (C4, reinicio a la posición inicial). n = número de
recorridos. (a) Recorridos completados sin intervención; (b) paradas del guía superadas
(parada sin colisión y 10 s sin fallo tras reanudar); (c) pasos con separación dentro de
la banda 0,20–0,45 m; (d) pasos fuera del carril (verdad del simulador).

**Figura 4. Recorrido de evaluación con la política final** (SAC v4). (a) Separación al
punto de referencia situado 0,08 m detrás del guía, con la banda objetivo sombreada; (b)
velocidad del guía (pose del simulador) y consigna lineal del seguidor. Las franjas grises
son las paradas del guía: el seguidor frena y vuelve a arrancar detrás de él sin tocarlo.

## Tablas

- `tabla_resultados.md` / `.csv`: métricas de cada evaluación (la tabla de resultados de
  la memoria).
- `tabla_entrenamiento.md`: episodios, pasos y horas de simulación de cada versión.

## Lo que conviene completar antes de entregar

1. **Controlador a mano con el perfil final.** La fila "Control a mano" viene de una prueba
   del 28/11 con un perfil anterior (velocidad máxima 0,25 m/s, carril a 2 s) y solo tiene
   3 recorridos. Para una comparación justa:
   ```bash
   python3 p3_entrenar.py --evaluar --politica heuristica --perfil sim --episodios 10
   ```
   y cambiar en `figuras_config.json` la carpeta de "Control a mano" por la nueva
   (`registros/evaluacion/heuristica_evaluacion_C4_<fecha>`).
2. **Evaluación final con 10 recorridos (opcional).** La v4 tiene 7 recorridos: 6
   completados y 1 terminado por "guía lejos" a los 311 pasos. El anexo B pide al menos 2
   en C4, así que basta, pero 10 dan una cifra más sólida.
3. **v1 a v3 no se evaluaron con la regla de carril de 4 s.** En la memoria hay que decir
   que cada versión se evaluó con su propio perfil (ver las notas de `tabla_resultados.md`).
