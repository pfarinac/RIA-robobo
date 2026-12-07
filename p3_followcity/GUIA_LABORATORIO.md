# Guía del robot real (parte 7): conexión, calibración, evaluación y vídeo

Todo lo necesario para la parte real de la P3, en orden. El enunciado (3.3 y 4) pide reducir
el *reality gap* y **medirlo con las mismas métricas antes y después** del ajuste, con la
misma iluminación en el aula, y grabar el **vídeo de la demostración** (obligatorio en la
entrega). Por eso el orden es: conectar → evaluar ANTES → calibrar → evaluar DESPUÉS y grabar.

Tiempo total estimado: **2,5–3 horas**.

| Paso | Qué | Tiempo |
|---|---|---|
| 0 | Preparación (en casa) | 10 min |
| 1 | Montaje: robots, móviles y red | 15 min |
| 2 | Contenedor, puente y comprobaciones | 15 min |
| 3 | Guía: control manual del profesorado | 10 min |
| 4 | Evaluación ANTES de calibrar | 20–25 min |
| 5 | Calibrar motores | 20 min |
| 6 | Calibrar la detección del guía | 20 min |
| 7 | Calibrar el carril | 25 min |
| 8 | Evaluación DESPUÉS y vídeo | 30 min |
| 9 | Guardar y traer los datos | 5 min |

Si falta tiempo, lo imprescindible es: **4 (ANTES) → 5 (motores) → 8 (DESPUÉS y vídeo)**.
Con eso ya hay comparación antes/después y demostración.

---

## 0. Preparación (en casa, antes de ir)

Material:
- [ ] Portátil con Docker y la carpeta `p3_followcity` actualizada.
- [ ] **Cinta métrica** y **cinta adhesiva o rotulador** para marcar posiciones en el suelo.
- [ ] Un **móvil para grabar** el vídeo (y otro, o el portátil, para conducir el guía).
- [ ] Python en Windows con las librerías del control del guía (paso 3):
  ```powershell
  pip install robobopy robobopy-videostream opencv-python numpy
  ```
- [ ] Esta guía y la **hoja de anotación** del final (impresa o en el móvil).

Comprobación del código, dentro del contenedor:
```bash
cd /docker-ros/ws/RIA-robobo/p3_followcity
python3 perfil.py --perfil real > /dev/null && echo "perfil real OK"
for f in tests/test_*.py; do python3 $f | tail -1; done
```

El perfil real (`perfiles/perfil_real.json`) parte de **los mismos valores que el
simulador**: escalas de motor 0,5 y −0,5, umbrales del carril y normalización del tamaño del
guía. Esa es la situación ANTES. La política es la final: `modelos/p3_sac_seed2026.zip`
(SAC v4, 369 episodios).

---

## 1. Montaje: robots, móviles y red

Hay **dos Robobos**, cada uno con su móvil:

| Robot | Lo controla | Dirección |
|---|---|---|
| **Seguidor** (el vuestro) | el puente ROS 2 y `p3_entrenar.py`, dentro del contenedor | IP del **móvil del seguidor** |
| **Guía** | el control remoto del profesorado (paso 3), fuera del contenedor | IP del **móvil del guía** |

Para **cada** Robobo:
1. Base **encendida y con batería**, móvil bien puesto en el soporte.
2. En el móvil, abrid la **app de Robobo** de clase y conectadla por **Bluetooth a su base**
   (sale con un nombre tipo `ROB-xxxx`).
3. Cuando conecte, la app muestra la **IP del móvil**. **Apuntadla** e indicad de qué robot es.
4. Dejad la **pantalla encendida**: si el móvil se bloquea, se corta la conexión.

En el **móvil del seguidor**, comprobad además en los ajustes de la app que están activados el
**streaming de vídeo** (cámara) y el **reconocimiento de objetos** (detección del guía). Si
no lo encontráis, preguntad al profesorado.

**Red:** el portátil y los dos móviles tienen que estar en **la misma red WiFi** (la del
laboratorio).

---

## 2. Contenedor, puente y comprobaciones

Arrancad el contenedor como siempre (`.\start.ps1` y dos ventanas con `.\terminal.ps1`).
**El simulador no hace falta.**

**Terminal B**: comprobad que llegáis al móvil del seguidor:
```bash
ping -c 3 <IP_SEGUIDOR>
nc -zv <IP_SEGUIDOR> 40404     # control del robot
nc -zv <IP_SEGUIDOR> 40405     # vídeo de la cámara
```
Los dos `nc` tienen que decir `succeeded` u `open`.

**Terminal A**: el puente, con la IP del **seguidor** y **sin** el módulo `sim`. Se deja
abierto todo el rato:
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_SEGUIDOR> \
    -p modules:="['camera','object_recognition']"
```

**Terminal B**, desde `p3_followcity`:
```bash
cd /docker-ros/ws/RIA-robobo/p3_followcity

# a) ¿Llegan imagen, IR y detecciones? Apuntad la frecuencia (Hz) y la resolución
python3 herramientas/comprobar_puente.py --perfil real

# b) ¿Se detecta al guía? Ponedlo delante del seguidor; apuntad la etiqueta y la confianza
python3 herramientas/inspeccionar_guia.py --perfil real          # Ctrl+C para salir

# c) ¿Se mueve? 10 cm/s durante 3 s, con espacio delante
python3 herramientas/avanzar_recto.py --perfil real --velocidad 0.10 --duracion 3
```

Con `--perfil real`, el script pide confirmación antes de mover el robot y limita
cada avance a 5 segundos. Dejad espacio libre delante; `Ctrl+C` ordena la parada.

Ajustes en `perfiles/perfil_real.json` según lo que salga:
- **Resolución:** si no es 480×640, cambiad `camara.resolucion_ancho_px` / `resolucion_alto_px`
  y `guia.ancho_imagen_px` / `alto_imagen_px`.
- **Etiqueta:** `guia.etiquetas_validas` está vacía (acepta todas). Si se detectan otros
  objetos además del guía, poned la etiqueta del guía, por ejemplo `["robobo"]`.
- **Frecuencia:** apuntadla en `camara.frecuencia_esperada_hz`.

Es normal que en c) gire o vaya a una velocidad distinta de la pedida: se corrige en el paso 5.

---

## 3. Guía: control manual del profesorado

Mientras el profesorado termina el script automático del guía (con PID), el guía se conduce a
mano con su control remoto (`herramientas/teleop_robobo.py`). Se ejecuta **fuera del
contenedor**, con Python de Windows: en otro portátil o en una ventana de PowerShell. Dentro
del contenedor el navegador no llegaría a la página.

```powershell
cd <ruta>\p3_followcity\herramientas
python teleop_robobo.py --ip <IP_GUIA> --sin-video
```

- Abrid `http://localhost:8000` en ese portátil, o desde un móvil la dirección que imprime al
  arrancar (misma WiFi).
- Mantener **Izquierda** avanza girando a la izquierda, **Derecha** a la derecha y **los dos**
  recto. **Al soltar, se para.** Teclado: ← → y ↑. Si la página deja de enviar órdenes, el
  guía se para solo en 0,5 s.
- `--sin-video`: la cámara del guía no hace falta y así no se gasta WiFi.

**Cómo conducirlo para imitar C4:**
- **Velocidad** (deslizador, unidades de rueda): variadla entre **20 y 40** durante el
  recorrido, sin pasar de 40. Es el rango de velocidad de C4 en el simulador (10–40).
- **Paradas:** soltad los botones **2–3 s**, unas **3–4 veces** por recorrido de 120 s, y
  volved a arrancar.
- **Recorrido:** por el **anillo exterior**, por el centro del carril y con giros suaves.
- **Arranque:** colocad el seguidor ~0,40 m detrás y arrancad el guía cuando el script del
  seguidor haya empezado el recorrido (ver paso 4).

**Para comparar ANTES y DESPUÉS de forma justa:** que conduzca **siempre la misma persona y
con el mismo patrón** (por ejemplo, 30 en curvas, 40 en rectas y parada de 3 s en las mismas
marcas de la pista). Apuntad cuántas paradas hizo el guía en cada recorrido. En la memoria hay
que decir que el guía real se condujo a mano con el control del profesorado.

Si el profesorado publica el script automático, se usa ese en su lugar. En el seguidor no
cambia nada.

---

## 4. Evaluación ANTES de calibrar

Con el seguidor ~0,40 m detrás del guía, en su carril:
```bash
python3 p3_entrenar.py --evaluar --perfil real --episodios 2 --imagenes 2
```

- Al empezar cada recorrido sale `Coloca el seguidor detrás del guía, en su carril...`. Espera
  hasta 60 s a ver guía y carril, y arranca solo. Entonces arrancad el guía.
- Cada recorrido dura **120 s** o termina antes por **parada operativa**: contacto (IR), guía
  sin ver 3 s, o carril sin ver 4 s (8 s si el guía lo tapa).
- **Ctrl+C detiene el robot en cualquier momento.** Si va a chocar o a salirse mucho, paradlo:
  cuenta como intervención.
- `--imagenes 2` guarda una imagen cada 2 pasos (~240 por recorrido): con la detección dibujada
  (`imagenes/*.jpg`) y limpia (`imagenes/crudas/*.png` + `detecciones.csv`). Con las limpias se
  puede reajustar el carril después, fuera del laboratorio.
- **Grabad vídeo** y rellenad la hoja de anotación (final de esta guía). En el real no hay
  posición "verdadera": las salidas de carril y los contactos que contéis a mano son la
  referencia, y el script da además sus estimaciones por percepción.

Si no se mueve, gira al revés o va demasiado rápido, también es un resultado: es justo lo que
mide el ANTES. Haced al menos un intento, anotadlo y seguid.

---

## 5. Calibrar motores

El script envía una consigna fija durante un tiempo conocido; vosotros medís y él calcula la
escala. **3 veces cada modo**; en la última, `--escribir` guarda la media en el perfil (y deja
una copia del perfil anterior).

```bash
# Recta: marcad la posición inicial (por ejemplo, la rueda trasera) y medid lo recorrido
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5
python3 herramientas/calibrar_motores.py --perfil real --modo recta --consigna 0.10 --segundos 5 --escribir

# Giro sobre sí mismo: marcad hacia dónde mira; decid los grados girados y hacia qué lado
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4
python3 herramientas/calibrar_motores.py --perfil real --modo giro --consigna 0.5 --segundos 4 --escribir
```

- **El sentido del giro importa:** en el simulador `angular.z` > 0 gira a la derecha (por eso
  `escala_w` es negativa). El script deduce el signo de vuestra respuesta.
- Las medidas quedan en `registros/calibracion_motores.csv` y van a la memoria.

---

## 6. Calibrar la detección del guía

Con el **guía parado** delante del seguidor, centrado y alineado. Medid entre **el mismo punto
de los dos robots** (por ejemplo, trasera con trasera), que es la distancia de centro a centro:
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

El análisis compara con lo que mide el simulador (tamaño ≈ 0,16 / distancia) y recomienda un
valor de `guia.escala_tamano`. **Ponedlo a mano** en `perfiles/perfil_real.json`. Así la
política ve al guía real del mismo tamaño que al simulado a la misma distancia, y es eso lo que
decide cuánto acelera o frena.

---

## 7. Calibrar el carril

**a) ¿Se ven las líneas con los umbrales del simulador?** Moved el seguidor a mano por la
pista mientras se guardan imágenes con la detección dibujada:
```bash
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --salida registros/carril_real_vivo --cada 2
```
Con `--perfil real`, la herramienta llama a `smartphone/start_camera` antes de esperar imágenes.
Revisad unas cuantas en `registros/carril_real_vivo/`. Si las líneas no salen, o el suelo sale
como línea por los reflejos, ajustad `carril.hsv_linea_min` / `hsv_linea_max`. Por ejemplo, si
el suelo brilla, subid el tercer valor de `hsv_linea_min` (brillo mínimo). Si no está claro,
mandadme unas imágenes.

**b) Calibración geométrica** en un **tramo recto**, 3 fotos por posición:
```bash
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0   --rot 0   --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.05  --rot 0   --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral -0.05 --rot 0   --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0   --rot 15  --muestras 3
python3 herramientas/inspeccionar_carril.py --perfil real --tilt --capturar registros/carril_real --lateral 0.0   --rot -15 --muestras 3
python3 herramientas/calibrar_carril.py --perfil real --carpeta registros/carril_real --escribir
```
Convención: `--lateral` > 0 con el robot 5 cm a la **derecha** del centro del carril; `--rot` > 0
girado 15° a la **derecha**.

---

## 8. Evaluación DESPUÉS y vídeo de la demostración

Igual que en el paso 4, con el perfil ya calibrado y **la misma iluminación**. Mínimo 2
recorridos en C4 (anexo B); mejor 3–5 si da tiempo:
```bash
python3 p3_entrenar.py --evaluar --perfil real --episodios 3 --imagenes 2
```

**Grabad en vídeo el mejor recorrido entero**: es el vídeo de la demostración que va en el
`.zip`. Mejor en horizontal, que se vean los dos robots y el carril, y sin cortes.

---

## 9. Guardar y traer los datos

```bash
cp perfiles/perfil_real.json versiones/v4_final/perfil_real_calibrado.json
mkdir -p versiones/v4_final/registros_real
cp -r registros/evaluacion/*_evaluacion_C4_$(date +%Y%m%d)_* versiones/v4_final/registros_real/ 2>/dev/null
cp registros/calibracion_*.csv versiones/v4_final/registros_real/ 2>/dev/null
```

Todo queda en la carpeta del repositorio; avisadme y lo leo de ahí:
- las carpetas nuevas de `registros/evaluacion/` (ANTES y DESPUÉS), con `imagenes/`;
- `registros/calibracion_motores.csv`, `registros/calibracion_guia_real.csv`,
  `registros/carril_real*` y `figuras/calibracion_guia.png`;
- `perfiles/perfil_real.json` y las copias `perfil_real.antes_calibrar_*.json`;
- la hoja de anotación (una foto basta) y los vídeos.

---

## Problemas frecuentes

| Síntoma | Qué mirar |
|---|---|
| El puente se queda en `wait...` | IP mal puesta (¿es la del seguidor?), el móvil en otra red o la app no conectada a la base |
| `nc` no conecta a 40404 / 40405 | Portátil y móvil en redes distintas, o la app cerrada o con la pantalla bloqueada |
| `comprobar_puente` no recibe imágenes | Streaming de vídeo desactivado en la app; activadlo y relanzad el puente |
| No llegan detecciones o nunca sale el guía | Reconocimiento de objetos desactivado en la app, o el guía fuera de la imagen (el script pone la cámara a 105°) |
| Detecta cosas que no son el guía | Poned la etiqueta del guía en `guia.etiquetas_validas` |
| El seguidor no se mueve pero llegan sensores | Base sin Bluetooth o con poca batería |
| Gira hacia el lado contrario o va muy rápido | Normal antes del paso 5: lo corrige `calibrar_motores.py` |
| Para enseguida con `carril_perdido` | Las líneas reales no se detectan: paso 7 a) |
| Para enseguida con `guia_perdido` | El guía no se detecta o se aleja: comprobad b) del paso 2 y conducid el guía más despacio |
| El control del guía no abre la página | Lanzadlo fuera del contenedor (PowerShell) y abrid `http://localhost:8000` |

---

## Hoja de anotación (una fila por recorrido)

Fecha: ____________  Hora ANTES: ______  Hora DESPUÉS: ______  ¿Misma iluminación? ______

Conductor del guía: ____________  Patrón: velocidad ____ / paradas de ____ s en ____________

| Fase | Recorrido | ¿Completado sin intervención? | Salidas de carril | Contactos con el guía | Paradas del guía / superadas | Observaciones |
|---|---|---|---|---|---|---|
| ANTES | 1 | | | | / | |
| ANTES | 2 | | | | / | |
| DESPUÉS | 1 | | | | / | |
| DESPUÉS | 2 | | | | / | |
| DESPUÉS | 3 | | | | / | |

Resolución de la cámara: ______  Frecuencia: ______ Hz  Etiqueta del guía: ______

Escalas calibradas: `escala_v` = ______  `escala_w` = ______  `escala_tamano` = ______
