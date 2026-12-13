"""Adaptador ROS 2 de la percepción del carril.

Se suscribe a ``smartphone/camera/image_raw`` (sensor_msgs/Image, bgr8),
guarda solo el último fotograma con su instante de llegada y lo procesa bajo
demanda (en cada paso de control), para no gastar CPU en fotogramas que la
política nunca usará. Mismo código en simulación y en real.

En real, al crearse llama a ``smartphone/start_camera`` (ver ros_camara.py)
y, si esperando una imagen pasan unos segundos sin ninguna, lo vuelve a pedir.
"""

import time

import numpy as np
import rclpy
from sensor_msgs.msg import Image

from percepcion_carril import ObservacionCarril, PercepcionCarril
from ros_camara import iniciar_camara


def imagen_a_numpy(msg, espejo=False):
    """sensor_msgs/Image (bgr8 o rgb8) -> array BGR (alto, ancho, 3) sin cv_bridge.

    ``espejo``: voltear en horizontal. La cámara frontal del móvil real envía
    la imagen en espejo (perfil real, ``camara.espejo``); el simulador no."""
    datos = np.frombuffer(msg.data, np.uint8)
    paso = msg.step if msg.step else msg.width * 3
    img = datos.reshape(msg.height, paso)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding.lower() == 'rgb8':
        img = img[:, :, ::-1]
    if espejo:
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def imagen_en_espejo(perfil):
    """True si el perfil pide voltear la imagen de la cámara (robot real)."""
    return bool(perfil.camara.get('espejo', False))


class SuscriptorCarril:
    """Suscripción a image_raw que alimenta una PercepcionCarril."""

    def __init__(self, nodo, perfil, log=None):
        """Se suscribe a camera/image_raw y pide al puente que arranque la cámara (real)."""
        self.nodo = nodo
        self._log = log
        self.perfil = perfil
        self.percepcion = PercepcionCarril(perfil.carril, perfil.seguridad)
        self.antiguedad_max = float(perfil.camara.antiguedad_max_imagen_s)
        self.espejo = imagen_en_espejo(perfil)
        self.n_imagenes = 0
        self._msg = None
        self._t_llegada = None
        self._procesada = None          # n_imagenes del último fotograma procesado
        nodo.create_subscription(Image, perfil.topic('topic_imagen'), self._callback, 1)
        iniciar_camara(nodo, perfil, log=log)

    def _callback(self, msg):
        """Guarda la última imagen y su instante de llegada (se procesa al observar)."""
        self._msg = msg
        self._t_llegada = time.monotonic()
        self.n_imagenes += 1

    def reiniciar(self):
        """Reinicia la percepción del carril al empezar un episodio."""
        self.percepcion.reiniciar(time.monotonic())
        self._procesada = None

    def ultima_imagen(self):
        """(imagen BGR, instante de llegada) o (None, None)."""
        if self._msg is None:
            return None, None
        return imagen_a_numpy(self._msg, self.espejo), self._t_llegada

    def observar(self, excluir=None):
        """Procesa el último fotograma si es nuevo y está dentro de la antigüedad máxima.
        ``excluir``: zonas de la imagen que no deben tomarse por líneas (el guía)."""
        ahora = time.monotonic()
        if self._msg is None or ahora - self._t_llegada > self.antiguedad_max:
            # Sin imagen reciente: cuenta como carril no visto.
            obs = ObservacionCarril(motivo_invalida='imagen_antigua' if self._msg else 'sin_imagen')
            obs.edad_imagen_s = (ahora - self._t_llegada) if self._t_llegada else float('inf')
            obs.tiempo_sin = min(1.0, self.percepcion.segundos_sin_carril(ahora)
                                 / self.percepcion.tiempo_max_sin)
            return obs
        if self._procesada == self.n_imagenes:
            return self.percepcion.ultima       # mismo fotograma: no se reprocesa
        self._procesada = self.n_imagenes
        img, t_img = self.ultima_imagen()
        return self.percepcion.procesar(img, t_imagen=t_img, t=ahora, excluir=excluir)

    def esperar_imagen(self, timeout_s, spin=None):
        """Espera a que llegue una imagen nueva (True) o se agote el tiempo (False); en el
        real vuelve a pedir que arranque la cámara si no publica.
        """
        spin = spin or (lambda: rclpy.spin_once(self.nodo, timeout_sec=0.05))
        n0, inicio = self.n_imagenes, time.monotonic()
        limite = inicio + timeout_s
        while time.monotonic() < limite:
            spin()
            if self.n_imagenes > n0:
                return True
            if time.monotonic() - inicio > 3.0:
                # En real: la cámara no publica; volver a pedir que arranque
                # (iniciar_camara no repite antes de 4 s).
                iniciar_camara(self.nodo, self.perfil, log=self._log)
        return False
