# P3 · Seguimiento autónomo del guía en la RoboboCity (C4)

Miguel Armesto Dapena y Pablo Fariña Clemente · Robótica Inteligente Aplicada · 2026/27

Código, perfiles, modelos y registros de la práctica. La memoria, la declaración de uso
de IA y el vídeo se entregan aparte.

## Contenido

| Carpeta o archivo | Qué hay |
|---|---|
| `follow_city_p3_env.py` | Entorno Gymnasium común a simulación y robot real: observación de 12 componentes, acción (v, w), recompensa, parada operativa y registros. |
| `percepcion_carril.py` | Detección del carril con OpenCV (máscara HSV, modelo geométrico, validez). |
| `percepcion_guia.py` | Redescripción del guía (visible, x, tamaño, última x, tiempo perdido). |
| `detector_guia_cnn.py` | Detector propio del guía (YOLOv8n de una clase) para el robot real. |
| `ros_camara.py`, `ros_carril.py`, `ros_guia.py` | Conexión con ROS 2: cámara, imagen y detecciones. |
| `recompensa_metricas.py` | Recompensa y métricas del anexo B (salidas de carril, contactos, paradas). |
| `sim_privilegiado.py` | Información privilegiada del simulador (solo recompensa y métricas en simulación). |
| `perfil.py` | Carga y validación de los perfiles (todo parámetro con unidad). |
| `p3_entrenar.py` | Entrenamiento y evaluación con SAC (Stable-Baselines3). |
| `controlador_heuristico.py` | Controlador a mano usado como línea base. |
| `puente.py`, `registro.py` | Lanzamiento del puente robobo_ros2 y escritura de los CSV. |
| `herramientas/` | Calibraciones (motores, carril, guía), captura, etiquetado y entrenamiento del detector, comprobaciones y figuras. |
| `tests/` | Pruebas sin ROS de percepción, perfiles, recompensa y métricas. |
| `perfiles/` | `perfil_sim.json`, `perfil_sim_aleatorio.json` (reentrenamiento con aleatorización de dominio) y `perfil_real.json`. |
| `modelos/` | `p3_sac_seed2027.zip` (**modelo final**), `p3_sac_seed2026.zip` (v4) y `detector_guia.pt` (detector propio). |
| `registros/` | Entrenamiento y evaluaciones (`pasos.csv` y `episodios.csv`), calibraciones y entrenamiento del detector. |
| `versiones/` | Registros de entrenamiento y evaluación de las versiones v1–v4. |
| `figuras/` | Figuras y tablas generadas desde los registros (`figuras/memoria/` son las de la memoria). |
| `README.md`, `GUIA_LABORATORIO.md` | Documentación detallada de cada módulo y del trabajo en el laboratorio. |

## Requisitos

ROS 2 Jazzy con `robobo_ros2` (contenedor de la asignatura), Python 3 con `gymnasium`,
`stable-baselines3`, `opencv-python`, `numpy`, `matplotlib` y, para el robot real,
`ultralytics` (detector del guía).

## Cambiar de entorno

El código es el mismo en simulación y en el robot real: solo cambia el perfil con
`--perfil sim`, `--perfil real` o la ruta a un JSON. No hay que modificar el código.

## Comandos (desde `p3_followcity/`)

```bash
# Entrenar en simulación (C4) y evaluar al terminar
python3 p3_entrenar.py --entrenar --perfil sim --seed 2026 --episodios-entrenamiento 300

# Reanudar un entrenamiento (el modelo final continúa v4 con aleatorización de dominio)
python3 p3_entrenar.py --continuar modelos/p3_sac_seed2027 \
        --perfil perfiles/perfil_sim_aleatorio.json --episodios-entrenamiento 500

# Evaluar el modelo final en simulación
python3 p3_entrenar.py --evaluar --perfil sim --modelo modelos/p3_sac_seed2027.zip --episodios 5

# Ejecutar y evaluar en el Robobo real (puente lanzado aparte con la IP del seguidor)
python3 p3_entrenar.py --evaluar --perfil real --modelo modelos/p3_sac_seed2027.zip --episodios 3

# Línea base: controlador a mano
python3 p3_entrenar.py --evaluar --politica heuristica --perfil sim --episodios 5

# Pruebas y figuras de la memoria
for t in tests/test_*.py; do python3 "$t"; done
python3 herramientas/figuras_memoria_p3.py --salida figuras/memoria
```

Calibraciones del robot real (motores, carril y tamaño del guía) y detector propio: ver
`GUIA_LABORATORIO.md` (`calibrar_motores.py`, `calibrar_carril.py`, `inspeccionar_guia.py
--calibrar`, `capturar_dataset_guia.py`, `etiquetar_guia.py` y `entrenar_detector_guia.py`).

## Qué no se incluye

Por tamaño, no van las imágenes guardadas en cada evaluación, los puntos de control
intermedios de SAC, el conjunto de imágenes del detector (540 imágenes, 111 MB) ni los
pesos base `yolov8n.pt`, que ultralytics descarga solo. El programa del guía real es del
profesorado y tampoco se incluye.
