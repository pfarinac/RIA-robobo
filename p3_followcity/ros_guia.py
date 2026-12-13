"""Adaptador ROS 2 de la percepción del guía.

Alimenta ``PercepcionGuia`` desde una de dos fuentes, según ``guia.fuente``
del perfil:

- ``detected_object`` (por defecto, y siempre en simulación): el
  reconocedor de objetos del teléfono, topic ``smartphone/detected_object``.
- ``cnn`` (robot real): nuestra CNN (detector_guia_cnn.py) sobre
  ``camera/image_raw``, como mucho una imagen cada ``guia.cnn_periodo_s``.
  Cada detección se entrega con los mismos campos que DetectedObject y como
  timestamp el número de imagen procesada, así que el resto del código no
  cambia.

Los nombres de topics y todos los umbrales salen del perfil.
"""

import time
from types import SimpleNamespace

import rclpy
from robobo_ros2_interfaces.msg import DetectedObject
from sensor_msgs.msg import Image

from percepcion_guia import PercepcionGuia
from ros_camara import iniciar_camara

try:
    from robobo_ros2_interfaces.srv import StartObjectRecognition
except ImportError:  # versiones del puente sin el servicio
    StartObjectRecognition = None


class SuscriptorGuia:
    """Suscripción (detected_object o image_raw + CNN) que alimenta una PercepcionGuia."""

    def __init__(self, nodo, perfil, iniciar_reconocimiento=True, log=None):
        """Elige la fuente de detecciones del perfil: detected_object (simulación) o la CNN
        propia sobre la imagen de la cámara (real).
        """
        self.nodo = nodo
        self.perfil = perfil
        self.percepcion = PercepcionGuia(perfil.guia)
        self.n_mensajes = 0          # detecciones recibidas (o producidas por la CNN)
        self.ultimo_mensaje = None   # última detección sin filtrar (campos de DetectedObject)
        self._log = log or (lambda texto: nodo.get_logger().info(texto))
        self.fuente = perfil.guia.get('fuente', 'detected_object')
        if self.fuente == 'cnn':
            self._iniciar_cnn()
            return
        topic = perfil.topic('topic_objeto')
        nodo.create_subscription(DetectedObject, topic, self._callback, 10)
        if iniciar_reconocimiento:
            self.iniciar_reconocimiento()

    def _callback(self, msg):
        """Callback de detected_object: pasa la detección a la percepción del guía."""
        self.n_mensajes += 1
        self.ultimo_mensaje = msg
        self.percepcion.actualizar(msg, t_llegada=time.monotonic())

    # ------------------------------------------------------------------
    # Fuente CNN
    # ------------------------------------------------------------------
    def _iniciar_cnn(self):
        """Carga la CNN del perfil y se suscribe a la imagen de la cámara."""
        from detector_guia_cnn import DetectorGuiaCNN
        from ros_carril import imagen_a_numpy, imagen_en_espejo
        g = self.perfil.guia
        self._imagen_a_numpy = imagen_a_numpy
        self._espejo = imagen_en_espejo(self.perfil)
        self._log('Guía: cargando la CNN {} ...'.format(g.cnn_modelo))
        self.detector = DetectorGuiaCNN(self.perfil.ruta_relativa(g.cnn_modelo),
                                        imgsz=g.cnn_imgsz, confianza_min=g.confianza_min)
        self._log('Guía: CNN lista ({:.0f} ms por imagen).'.format(self.detector.ultimo_ms))
        self.cnn_periodo = float(g.cnn_periodo_s)
        self.n_imagenes_procesadas = 0
        self.ms_inferencia = []      # tiempos de inferencia (diagnóstico)
        self._t_ultima_inferencia = -1e9
        self.nodo.create_subscription(Image, self.perfil.topic('topic_imagen'),
                                      self._callback_imagen, 1)
        iniciar_camara(self.nodo, self.perfil, log=self._log)

    def _callback_imagen(self, msg):
        """Ejecuta la CNN como mucho cada cnn_periodo_s sobre la imagen (volteada si hace
        falta) y convierte la detección al formato de DetectedObject.
        """
        t_llegada = time.monotonic()
        if t_llegada - self._t_ultima_inferencia < self.cnn_periodo:
            return
        self._t_ultima_inferencia = t_llegada
        det = self.detector.detectar(self._imagen_a_numpy(msg, self._espejo))
        self.n_imagenes_procesadas += 1
        self.ms_inferencia.append(self.detector.ultimo_ms)
        del self.ms_inferencia[:-200]
        if det is None:
            return   # sin guía en esta imagen: la anterior caduca sola
        det = SimpleNamespace(
            x=int(round(det['x'])), y=int(round(det['y'])),
            width=int(round(det['width'])), height=int(round(det['height'])),
            confidence=det['confidence'], label=det['label'],
            timestamp=self.n_imagenes_procesadas)
        self._callback_deteccion(det, t_llegada)

    def _callback_deteccion(self, det, t_llegada):
        """Registra una detección (de la CNN) y la pasa a la percepción del guía."""
        self.n_mensajes += 1
        self.ultimo_mensaje = det
        self.percepcion.actualizar(det, t_llegada=t_llegada)

    def iniciar_reconocimiento(self, timeout_s=3.0):
        """Llama a start_object_recognition si existe.

        El nodo del puente lo arranca solo al crearse, pero tras un reinicio
        de la simulación o del teléfono conviene pedirlo de nuevo. Con la
        fuente CNN no hace falta.
        """
        if self.fuente == 'cnn':
            return True
        if StartObjectRecognition is None or 'srv_iniciar_reconocimiento' not in self.perfil.ros:
            return False
        cliente = self.nodo.create_client(
            StartObjectRecognition, self.perfil.topic('srv_iniciar_reconocimiento'))
        if not cliente.wait_for_service(timeout_sec=timeout_s):
            self._log('Aviso: no responde start_object_recognition; '
                      "¿se lanzó el puente con el módulo 'object'?")
            return False
        futuro = cliente.call_async(StartObjectRecognition.Request())
        rclpy.spin_until_future_complete(self.nodo, futuro, timeout_sec=timeout_s)
        respuesta = futuro.result()
        return bool(respuesta is not None and respuesta.success)

    def reiniciar(self):
        """Reinicia la percepción del guía al empezar un episodio."""
        self.percepcion.reiniciar(time.monotonic())

    def observar(self):
        """Observación normalizada del guía en este instante."""
        return self.percepcion.observar(time.monotonic())

    def esperar_guia(self, timeout_s, spin=None):
        """Bloquea hasta ver al guía o agotar ``timeout_s``. Devuelve bool."""
        spin = spin or (lambda: rclpy.spin_once(self.nodo, timeout_sec=0.05))
        limite = time.monotonic() + timeout_s
        while time.monotonic() < limite:
            spin()
            if self.observar().visible:
                return True
        return False
