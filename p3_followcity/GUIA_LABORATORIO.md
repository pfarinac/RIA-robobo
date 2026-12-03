# Guía del laboratorio · Parte 7: transferencia al Robobo real

El enunciado (3.3 y 4) pide reducir el *reality gap* y **medirlo con las mismas métricas
antes y después** del ajuste, con la iluminación del aula constante, y grabar el vídeo de la
demostración. Por eso **el orden importa**: primero se evalúa sin calibrar (ANTES), después
se calibra y al final se vuelve a evaluar (DESPUÉS).

Tiempo estimado: unas 2–2,5 horas.

## 0. Antes de salir

- [ ] Portátil con Docker y este repositorio actualizado (la carpeta `p3_followcity` de hoy).
- [ ] **Cinta métrica** y **cinta adhesiva o rotulador** para marcar posiciones en el suelo.
- [ ] Un móvil para **grabar vídeo** (la demostración real es obligatoria en la entrega).
- [ ] Esta guía y la hoja de anotación del final (impresas o en el móvil).
- [ ] Comprobar en casa, dentro del contenedor:
  ```bash
  cd /docker-ros/ws/RIA-robobo/p3_followcity
  python3 perfil.py --perfil real > /dev/null && echo "perfil real OK"
  for f in tests/test_*.py; do python3 $f | tail -1; done
  ```

El perfil real parte de los **mismos valores que el simulador**: escalas de motor 0,5 y
−0,5, umbrales del carril y normalización del guía. Esa es la situación ANTES.

## 1. Conexión (15 min)

**Terminal A**: el puente, con la IP del móvil del Robobo y **sin** el módulo `sim`:
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_DEL_MOVIL> \
    -p modules:="['camera','object_recognition']"
```

**Terminal B**: comprobaciones rápidas:
```bash
python3 herramientas/comprobar_puente.py --perfil real
python3 herramientas/inspeccionar_guia.py --perfil real          # Ctrl+C para salir
```

Apuntad:
- **Frecuencia de imagen** (Hz) y **resolución** que da `comprobar_puente`. Si la
  resolución no es 480×640, cambiad `camara.resolucion_*` y `guia.ancho_imagen_px` /
  `alto_imagen_px` en `perfiles/perfil_real.json`.
- **Etiqueta** con la que aparece el guía en `inspeccionar_guia` y su confianza típica.
  `guia.etiquetas_validas` está vacía (acepta todas): si salen otros objetos detectados,
  poned ahí la etiqueta del guía.

## 2. Evaluación ANTES de calibrar (20–25 min)

Con el guía del profesorado en **C4** y el seguidor detrás de él en su carril:
```bash
python3 p3_entrenar.py --evaluar --perfil real --episodios 2 --imagenes 4
```

- Al empezar cada recorrido sale `Coloca el seguidor detrás del guía, en su carril...`.
  Espera hasta 60 s a ver guía y carril, y arranca solo.
- Cada recorrido dura 120 s o termina antes por parada operativa (contacto por IR, guía sin
  ver 3 s, o carril sin ver 4 s, 8 s si el guía lo tapa).
- **Ctrl+C detiene el robot en cualquier momento.** Si va a chocar o a salirse mucho,
  paradlo: cuenta como intervención.
- **Grabad vídeo** de los dos recorridos y rellenad la hoja (sección 7). En el robot real no
  hay "verdad" de posición, así que las salidas de carril y los contactos que contéis a mano
  son la referencia; el script da además sus estimaciones por percepción.

Si no se mueve, gira al revés o va muy rápido, no pasa nada: es justo lo que mide el
ANTES. Haced al menos un intento corto, anotadlo y seguid con la calibración.

## 3. Calibrar motores (20 min)

Cada medida: 5 s en recta o 4 s girando sobre sí mismo. Medid con la cinta y responded a
lo que pregunta el script. **3 veces cada modo**; en la última, `--escribir` guarda la
media en el perfil (y deja una copia del perfil anterior).

```bash
# Recta: marcad la posición inicial (por ejemplo, la rueda trasera) y medid lo recorrido
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5 --escribir

# Giro: marcad hacia dónde mira; decid los grados girados y si fue a la izquierda o a la derecha
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4 --escribir
```

**El sentido del giro importa:** en el simulador `angular.z` > 0 giraba a la derecha (por eso
`escala_w` es negativa). Si en el real gira a la izquierda, la escala saldrá positiva; el
script lo calcula solo a partir de vuestra respuesta.

Las medidas quedan en `registros/calibracion_motores.csv` (van a la memoria).

## 4. Calibrar la detección del guía (20 min)

Con el **guía parado** delante del seguidor, centrado y alineado. Medid la distancia entre
**el mismo punto de los dos robots** (por ejemplo, trasera con trasera), que es la distancia
de centro a centro. Tres distancias:
```bash
python3 herramientas/inspeccionar_guia.py --perfil real --calibrar --distancia 0.35 \
    --muestras 40 --salida registros/calibracion_guia_real.csv
python3 herramientas/inspeccionar_guia.py --perfil real --calibrar --distancia 0.40 \
    --muestras 40 --salida registros/calibracion_guia_real.csv
python3 herramientas/inspeccionar_guia.py --perfil real --calibrar --distancia 0.50 \
    --muestras 40 --salida registros/calibracion_guia_real.csv

python3 herramientas/analizar_calibracion_guia.py registros/calibracion_guia_real.csv \
    --modelo-sim 0.16 --figura figuras/calibracion_guia.png
```

El análisis compara con lo que mide el simulador (tamaño ≈ 0,16 / distancia, medido en la
parte 2) y recomienda un valor de `guia.escala_tamano`. Ponedlo a mano en
`perfiles/perfil_real.json`. Con eso, la política "ve" al guía real del mismo tamaño que al
simulado a la misma distancia, que es lo que decide cuánto acelera o frena.

## 5. Calibrar el carril (25 min)

Primero mirad si las líneas reales se detectan con los umbrales del simulador. Esto guarda
imágenes con la detección dibujada:
```bash
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --salida registros/carril_real_vivo --cada 5
```

Revisad unas cuantas en `registros/carril_real_vivo/`:
- **Si las líneas no salen o sale el suelo como línea** (reflejos), ajustad
  `carril.hsv_linea_min` y `hsv_linea_max` en el perfil real y repetid. Por ejemplo, subid
  el tercer valor de `hsv_linea_min` (brillo mínimo) si el suelo brilla. Enviadme unas
  imágenes si no queda claro.

Después, la calibración geométrica en un **tramo recto**, 3 fotos por posición:
```bash
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0  --rot 0   --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.05 --rot 0   --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral -0.05 --rot 0  --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0  --rot 15  --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0  --rot -15 --muestras 3
python3 herramientas/calibrar_carril.py --perfil real --carpeta registros/carril_real --escribir
```

Convención: `--lateral` > 0 con el robot 5 cm a la **derecha** del centro del carril;
`--rot` > 0 girado 15° a la **derecha**.

## 6. Evaluación DESPUÉS y vídeo de la demostración (25–30 min)

Igual que en el paso 2, con el perfil ya calibrado. Mínimo 2 recorridos en C4 (anexo B);
mejor 3–5 si da tiempo:
```bash
python3 p3_entrenar.py --evaluar --perfil real --episodios 3 --imagenes 4
```

**Grabad en vídeo** el mejor recorrido entero: es el vídeo de la demostración que va en el
.zip.

Al terminar, guardad una copia del perfil calibrado:
```bash
cp perfiles/perfil_real.json versiones/v4_final/perfil_real_calibrado.json
```

## 7. Hoja de anotación (una fila por recorrido)

| Fase | Recorrido | ¿Completado sin intervención? | Salidas de carril | Contactos con el guía | Paradas del guía / superadas | Observaciones |
|---|---|---|---|---|---|---|
| ANTES | 1 | | | | / | |
| ANTES | 2 | | | | / | |
| DESPUÉS | 1 | | | | / | |
| DESPUÉS | 2 | | | | / | |
| DESPUÉS | 3 | | | | / | |

Apuntad también la hora y que la iluminación del aula es la misma en ANTES y DESPUÉS.

## Qué traer de vuelta

Todo queda en la carpeta del repositorio. Avisadme y lo leo de ahí:
- las dos carpetas nuevas de `registros/evaluacion/` (ANTES y DESPUÉS)
  (con `imagenes/`);
- `registros/calibracion_motores.csv`, `registros/calibracion_guia_real.csv` y
  `registros/carril_real*`;
- `perfiles/perfil_real.json` y las copias `perfil_real.antes_calibrar_*.json`;
- la hoja de anotación (una foto basta) y los vídeos.
