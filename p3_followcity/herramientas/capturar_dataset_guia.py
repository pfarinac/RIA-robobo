#!/usr/bin/env python3
"""Guarda imágenes de la cámara del seguidor para entrenar el detector del guía.

Se ejecuta en el contenedor, con el puente del SEGUIDOR lanzado (como para
evaluar). Arranca la cámara (start_camera) y guarda una imagen cada
``--periodo`` segundos en ``dataset_guia/images/`` hasta ``--max`` imágenes o
Ctrl+C. Mientras tanto, mover al guía (teleop) y al seguidor (a mano) para
cubrir lo que se verá al evaluar:

  - distancias de 0,2 a 0,9 m, guía a la izquierda, centrado y a la derecha;
  - en recta y en curva, de frente y algo girado;
  - con el guía parcialmente fuera de la imagen;
  - unas 30-50 imágenes SIN guía (--prefijo sin_guia), para que la red
    aprenda a no ver guías en las líneas, las señales o las paredes.

    python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo recta --max 120
    python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo curva --max 120
    python3 herramientas/capturar_dataset_guia.py --perfil real --prefijo sin_guia --max 40

Cada imagen se guarda como <prefijo>_<fecha>_<n>.jpg; varias sesiones se
acumulan en la misma carpeta. Después: herramientas/etiquetar_guia.py.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from perfil import CARPETA_BASE, anadir_argumento_perfil, cargar_perfil  # noqa: E402
from ros_camara import iniciar_camara  # noqa: E402
from ros_carril import imagen_a_numpy, imagen_en_espejo  # noqa: E402


def main():
    """Guarda imágenes de la cámara cada --periodo segundos para el dataset del detector."""
    parser = anadir_argumento_perfil(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--periodo', type=float, default=0.5, help='s entre imágenes guardadas')
    parser.add_argument('--max', type=int, default=150, help='imágenes de esta sesión')
    parser.add_argument('--prefijo', default='guia',
                        help='texto al inicio del nombre (recta, curva, sin_guia...)')
    parser.add_argument('--carpeta', default='dataset_guia', help='carpeta del dataset')
    parser.add_argument('--espera', type=float, default=3.0,
                        help='s antes de empezar a guardar (para colocarse)')
    args = parser.parse_args()

    perfil = cargar_perfil(args.perfil)
    carpeta = Path(args.carpeta)
    if not carpeta.is_absolute():
        carpeta = CARPETA_BASE / carpeta
    (carpeta / 'images').mkdir(parents=True, exist_ok=True)
    (carpeta / 'labels').mkdir(parents=True, exist_ok=True)

    rclpy.init()
    nodo = Node('p3_capturar_dataset_guia')
    estado = {'msg': None, 'n': 0}

    def callback(msg):
        """Guarda la última imagen recibida."""
        estado['msg'] = msg
        estado['n'] += 1

    nodo.create_subscription(Image, perfil.topic('topic_imagen'), callback, 1)
    iniciar_camara(nodo, perfil, log=print)

    sello = datetime.now().strftime('%Y%m%d_%H%M%S')
    guardadas, n_usada = 0, 0
    inicio = time.monotonic()
    proxima = inicio + args.espera
    print('Esperando imágenes de {} ...'.format(perfil.topic('topic_imagen')))
    try:
        while rclpy.ok() and guardadas < args.max:
            rclpy.spin_once(nodo, timeout_sec=0.05)
            ahora = time.monotonic()
            if estado['msg'] is None:
                if ahora - inicio > 5.0:
                    iniciar_camara(nodo, perfil, log=print)   # no repite antes de 4 s
                continue
            if ahora < proxima or estado['n'] == n_usada:
                continue
            n_usada = estado['n']
            proxima = ahora + args.periodo
            img = imagen_a_numpy(estado['msg'], imagen_en_espejo(perfil))
            nombre = '{}_{}_{:04d}.jpg'.format(args.prefijo, sello, guardadas)
            cv2.imwrite(str(carpeta / 'images' / nombre), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            guardadas += 1
            print('\r{} / {}  ({}x{})  {}'.format(guardadas, args.max, img.shape[1],
                                                  img.shape[0], nombre), end='', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    total = len(list((carpeta / 'images').glob('*.jpg')))
    print('\nGuardadas {} imágenes en esta sesión; {} en total en {}'.format(
        guardadas, total, carpeta / 'images'))


if __name__ == '__main__':
    main()
