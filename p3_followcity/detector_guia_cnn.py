"""Detector del Robobo guía con una CNN propia (YOLOv8n reentrenada, una clase).

Sustituye en el robot real al reconocedor de objetos del teléfono
(``smartphone/detected_object``), que en la prueba del 03/12 daba cajas
mucho mayores que el guía. Procesa en el PC la imagen de
``camera/image_raw`` y devuelve la detección en el **mismo formato** que
``DetectedObject`` (centro x, y; ancho, alto; confianza; etiqueta;
timestamp), de modo que ``PercepcionGuia``, la observación de la política,
la zona que ignora el carril y los registros no cambian.

El modelo se entrena con herramientas/entrenar_detector_guia.py a partir de
imágenes de la cámara del seguidor (capturar_dataset_guia.py) etiquetadas
con etiquetar_guia.py. Necesita ``pip install ultralytics``.

Este módulo no depende de ROS, para poder probarlo con imágenes sueltas:

    python3 detector_guia_cnn.py modelos/detector_guia.pt imagen.jpg
"""

import sys
import time
from pathlib import Path


class ErrorDetector(RuntimeError):
    """No se puede cargar el detector (falta el modelo o ultralytics)."""


class DetectorGuiaCNN:
    """Envuelve un modelo YOLO de ultralytics y devuelve la mejor caja."""

    def __init__(self, ruta_modelo, imgsz=320, confianza_min=0.5, dispositivo='cpu'):
        """Carga los pesos YOLOv8 del detector propio del guía.

        ruta_modelo: archivo .pt entrenado con entrenar_detector_guia.py; imgsz: tamaño de
        entrada de la red (px); confianza_min: confianza mínima (0-1); dispositivo: cpu o cuda.
        """
        ruta = Path(ruta_modelo)
        if not ruta.is_file():
            raise ErrorDetector(
                'No existe el modelo del detector del guía: {}\n'
                'Pasos: capturar_dataset_guia.py -> etiquetar_guia.py -> '
                'entrenar_detector_guia.py (ver GUIA_LABORATORIO.md, paso 5b). '
                "Mientras tanto se puede usar \"guia.fuente\": \"detected_object\".".format(ruta))
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ErrorDetector('Falta ultralytics: pip install ultralytics '
                                '(--break-system-packages dentro del contenedor)') from error
        self.ruta = ruta
        self.imgsz = int(imgsz)
        self.confianza_min = float(confianza_min)
        self.dispositivo = dispositivo
        self.modelo = YOLO(str(ruta))
        self.nombres = self.modelo.names
        self.ultimo_ms = 0.0
        self._calentar()

    def _calentar(self):
        """La primera inferencia es lenta (inicialización): se hace aquí."""
        import numpy as np
        self.detectar(np.zeros((640, 480, 3), dtype=np.uint8))

    def detectar(self, imagen_bgr):
        """Imagen BGR (alto, ancho, 3) -> dict con x, y, width, height (px,
        x e y = centro de la caja), confidence y label; None si no hay guía."""
        t0 = time.perf_counter()
        resultado = self.modelo.predict(imagen_bgr, imgsz=self.imgsz,
                                        conf=self.confianza_min, device=self.dispositivo,
                                        max_det=5, verbose=False)[0]
        self.ultimo_ms = (time.perf_counter() - t0) * 1000.0
        cajas = resultado.boxes
        if cajas is None or len(cajas) == 0:
            return None
        i = int(cajas.conf.argmax())
        x, y, w, h = (float(v) for v in cajas.xywh[i].tolist())
        return {'x': x, 'y': y, 'width': w, 'height': h,
                'confidence': float(cajas.conf[i]),
                'label': str(self.nombres.get(int(cajas.cls[i]), 'guia'))}


def main():
    """Prueba por línea de comandos: detecta el guía en las imágenes indicadas."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    import cv2
    detector = DetectorGuiaCNN(sys.argv[1])
    for ruta in sys.argv[2:]:
        img = cv2.imread(ruta)
        if img is None:
            print('{}: no se puede leer'.format(ruta))
            continue
        det = detector.detectar(img)
        print('{}: {} ({:.0f} ms)'.format(ruta, det, detector.ultimo_ms))


if __name__ == '__main__':
    main()
