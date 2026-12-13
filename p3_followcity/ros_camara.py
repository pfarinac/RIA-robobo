"""Arranque de la cámara del smartphone a través del puente robobo_ros2.

En el robot real el puente crea ``smartphone/camera/image_raw`` pero no
arranca la cámara del teléfono: el topic existe y tiene publicador, pero no
publica nada hasta que alguien llama al servicio ``smartphone/start_camera``
(laboratorio del 03/12). En RoboboSim el puente la arranca solo, así que el
perfil de simulación no define ``ros.srv_iniciar_camara`` y aquí no se hace
nada.

El tipo del servicio se importa de ``robobo_ros2_interfaces.srv.StartCamera``
y, si esa versión del paquete lo llama de otra forma, se descubre en el grafo
de ROS a partir del nombre del servicio.
"""

import importlib
import time

import rclpy

# Último intento por nodo (id(nodo) -> instante monotónico), para no repetir
# la llamada cuando la piden a la vez el carril y el guía.
_ULTIMO_INTENTO = {}


def _tipo_servicio(nodo, nombre):
    """Tipo del servicio StartCamera: del paquete de interfaces si está instalado, o
    consultándolo a ROS 2 por su nombre.
    """
    try:
        from robobo_ros2_interfaces.srv import StartCamera
        return StartCamera
    except ImportError:
        pass
    for servicio, tipos in nodo.get_service_names_and_types():
        if servicio == nombre and tipos:
            paquete, _, clase = tipos[0].split('/')
            return getattr(importlib.import_module(paquete + '.srv'), clase)
    return None


def iniciar_camara(nodo, perfil, log=None, timeout_s=5.0, intervalo_min_s=4.0):
    """Llama a ``ros.srv_iniciar_camara`` si el perfil lo define.

    Devuelve True si el servicio respondió, False si no se pudo llamar y
    None si el perfil no lo pide (simulación). No repite la llamada al mismo
    nodo antes de ``intervalo_min_s``.
    """
    if 'srv_iniciar_camara' not in perfil.ros:
        return None
    log = log or (lambda texto: nodo.get_logger().info(texto))
    ahora = time.monotonic()
    if ahora - _ULTIMO_INTENTO.get(id(nodo), -1e9) < intervalo_min_s:
        return None
    _ULTIMO_INTENTO[id(nodo)] = ahora

    nombre = perfil.topic('srv_iniciar_camara')
    limite = ahora + timeout_s
    tipo = None
    while tipo is None and time.monotonic() < limite:
        tipo = _tipo_servicio(nodo, nombre)
        if tipo is None:
            rclpy.spin_once(nodo, timeout_sec=0.1)
    if tipo is None:
        log('Aviso: no encuentro el servicio {}; ¿está lanzado el puente con el '
            "módulo 'camera'?".format(nombre))
        return False
    cliente = nodo.create_client(tipo, nombre)
    try:
        if not cliente.wait_for_service(timeout_sec=max(0.1, limite - time.monotonic())):
            log('Aviso: el servicio {} no responde.'.format(nombre))
            return False
        futuro = cliente.call_async(tipo.Request())
        rclpy.spin_until_future_complete(nodo, futuro, timeout_sec=timeout_s)
        if futuro.result() is None:
            log('Aviso: {} no contestó a tiempo.'.format(nombre))
            return False
        log('Cámara arrancada ({}).'.format(nombre))
        return True
    finally:
        nodo.destroy_client(cliente)
