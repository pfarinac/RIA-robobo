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
| 5b | Detector CNN del guía: capturar, etiquetar, entrenar | 60–75 min |
| 6 | Calibrar la detección del guía | 20 min |
| 7 | Calibrar el carril | 25 min |
| 8 | Evaluación DESPUÉS y vídeo | 30 min |
| 9 | Guardar y traer los datos | 5 min |

Si falta tiempo, lo imprescindible es: **4 (ANTES) → 5 (motores) → 8 (DESPUÉS y vídeo)**.
Con eso ya hay comparación antes/después y demostración.

**Sesión del 07/12:** la evaluación ANTES ya existe: es la del 03/12, con el detector del móvil
y sin calibrar (terminó en contacto a los 25 s). Si se repite, tiene que ser con
`"guia.fuente": "detected_object"` y los valores de motores sin calibrar. Hoy: **2 → 5b (y 5
mientras entrena) → 6 → 7 → 8**.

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

# b) ¿Se detecta al guía? SOLO cuando ya esté entrenada la CNN (paso 5b)
python3 herramientas/inspeccionar_guia.py --perfil real          # Ctrl+C para salir

# c) ¿Se mueve? 10 cm/s durante 3 s, con espacio delante
python3 herramientas/avanzar_recto.py --perfil real --velocidad 0.10 --duracion 3
```

Con `--perfil real`, el script pide confirmación antes de mover el robot y limita
cada avance a 5 segundos. Dejad espacio libre delante; `Ctrl+C` ordena la parada.

**Cámara:** en el robot real el puente no arranca la cámara: `image_raw` existe pero no
publica nada. Ahora todos los scripts llaman solos al servicio `smartphone/start_camera` y verás
`Cámara arrancada (...)`. Si aun así no llega imagen, llamadlo a mano y repetid:
```bash
ros2 service call /robobo/robot_0/smartphone/start_camera robobo_ros2_interfaces/srv/StartCamera "{}"
```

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

## 5b. Detector del guía con CNN

El 03/12 el reconocedor de objetos del móvil daba cajas del 60–90 % del ancho de la imagen, y
la política creía que llevaba al guía encima. En real el guía se detecta ahora con **una CNN
nuestra** (YOLOv8n reentrenada con una sola clase, `guia`) sobre la imagen de `image_raw`. El
carril sigue con OpenCV. En `perfil_real.json` está `"guia.fuente": "cnn"`. Si hiciera falta
volver al detector del móvil, se cambia a `"detected_object"`.

Mientras se entrena el modelo (paso d) se pueden calibrar los motores (paso 5).

**a) Instalar ultralytics (una vez).** En el contenedor (terminal B):
```bash
pip install --break-system-packages ultralytics
python3 -c "import cv2, ultralytics; print('ok')"
```
Si el segundo comando falla con `libGL.so.1`:
```bash
pip uninstall -y --break-system-packages opencv-python
pip install --break-system-packages opencv-python-headless
```
En Windows (PowerShell), para etiquetar: `pip install opencv-python numpy`.

**b) Capturar imágenes** (contenedor, puente del seguidor lanzado). Mientras corre, moved al
guía con el teleop y al seguidor a mano. Objetivo: **~250 imágenes con guía y ~40 sin guía**:
```bash
python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo recta --max 120
python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo curva --max 120
python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo sin_guia --max 40
```
Tienen que salir:
- distancias de 0,2 a 0,9 m;
- el guía a la izquierda, centrado y a la derecha de la imagen;
- en recta y en curva, de frente y algo girado;
- **el guía cortado por un borde**, que es justo cuando lo perdimos el 03/12;
- los dos robots de pie, con la luz del laboratorio.

Las imágenes quedan en `p3_followcity/dataset_guia/images/`. Esa carpeta se ve también desde
Windows.

**c) Etiquetar** (Windows, PowerShell, en `...\ws\RIA-robobo\p3_followcity`):
```powershell
python herramientas\etiquetar_guia.py
```
- Arrastrad una caja que cubra **el robot guía entero** (base y móvil), justa a lo que se ve.
  Si sale cortado, la caja llega hasta el borde. Hacedlo igual en todas: el ancho de la caja es
  lo que la política usa como distancia.
- **Enter**: guardar y pasar a la siguiente. **n**: sin guía. **a / d**: anterior / siguiente.
  **q**: salir. Lo guardado se conserva y la próxima vez empieza en la primera sin etiquetar.
- Dos personas a la vez: una abre el programa y se salta la mitad con **d**, o cada una con
  la mitad de las imágenes en una copia de la carpeta. Al final se juntan las carpetas `labels/`.
- Revisar al final: `python herramientas\etiquetar_guia.py --revisar`.

**d) Entrenar** (contenedor; ~10–20 min en CPU; la primera vez descarga `yolov8n.pt`):
```bash
python3 herramientas/entrenar_detector_guia.py
```
Deja el modelo en `modelos/detector_guia.pt` e imprime la precisión, el recall y el mAP50 de
validación. Apuntadlos para la memoria. Las curvas y ejemplos quedan en
`registros/detector_guia/<fecha>/`. Si el mAP50 sale < 0,8, revisad las etiquetas y añadid
imágenes de lo que falle.

**e) Comprobar en vivo:**
```bash
python3 herramientas/inspeccionar_guia.py --perfil real
```
Moved al guía por delante. Tiene que salir `vis=1` con `label='guia'`, y `x` tiene que seguir
al guía: negativa a la izquierda, positiva a la derecha. Sin el guía delante, tiene que salir
`vis=0`. Al arrancar se imprime cuánto tarda la red por imagen; debería ser < 100 ms.

Con la CNN cambia el tamaño de las cajas: **hay que hacer el paso 6 con la CNN ya entrenada.**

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

**Antes de cada recorrido** el script no arranca hasta ver a la vez guía y carril, e imprime
cada 2 s lo que ve, por ejemplo `guía: sí (x=-0.05, tamaño=0.40) | carril: NO (sin_lineas)`.
Colocad el robot hasta que salgan los dos en `sí` y, cuando salga `empieza el recorrido`,
**arrancad el guía**. Comprobad que nada tapa la cámara (el 07/12 una mano o un objeto delante
de la cámara hizo que el robot empezara sin ver nada y girara a la izquierda buscando al guía).
El guía tiene que moverse: si se queda quieto o se sujeta con la mano, el seguidor se le acerca
hasta chocar.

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
| `comprobar_puente` no recibe imágenes | ¿Sale `Cámara arrancada`? Si no, llamad a `start_camera` a mano (paso 2). Si tampoco: streaming de vídeo desactivado en la app; activadlo y relanzad el puente |
| `No existe el modelo del detector del guía` | Falta el paso 5b, o el modelo no está en `modelos/detector_guia.pt` |
| `Falta ultralytics` o error de `libGL.so.1` | Paso 5b a) |
| La CNN ve guías donde no hay | Más imágenes `sin_guia` de esa zona (b), etiquetarlas con **n** y reentrenar; o subir `guia.confianza_min` |
| La CNN pierde al guía cerca o cortado | Más imágenes de esas situaciones y reentrenar |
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
