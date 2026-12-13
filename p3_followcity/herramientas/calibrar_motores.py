#!/usr/bin/env python3
"""Calibración de motores en el robot real (enunciado 3.3: "calibrar motores").

Envía por cmd_vel una consigna FIJA, sin aplicar escala_v/escala_w del perfil,
durante un tiempo conocido. Tú mides lo que ha hecho el robot y el script
calcula la escala que hay que poner en el perfil para que la acción de la
política (en m/s y rad/s reales) se cumpla:

    consigna enviada = acción · escala

Modo recta: el robot avanza en línea recta. Mide con cinta métrica la
distancia recorrida (mismo punto del robot, antes y después).

    python3 herramientas/calibrar_motores.py --perfil real --modo recta \
        --consigna 0.10 --segundos 5

Modo giro: el robot gira sobre sí mismo. Mide el ángulo girado (marca en el
suelo la dirección inicial y final, o cuenta vueltas) e indica el sentido.

    python3 herramientas/calibrar_motores.py --perfil real --modo giro \
        --consigna 0.5 --segundos 4

Repite cada modo 3 veces (y con dos consignas distintas si hay tiempo): el
script guarda cada medida en registros/calibracion_motores.csv y da la media.
Con --escribir actualiza escala_v / escala_w del perfil (se guarda una copia
del perfil anterior). Ctrl+C detiene el robot en cualquier momento.
"""

import argparse
import csv
import json
import math
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402

from perfil import anadir_argumento_perfil, cargar_perfil  # noqa: E402

CSV = Path('registros/calibracion_motores.csv')
CAMPOS = ['fecha', 'perfil', 'modo', 'consigna', 'segundos', 'medida', 'unidad',
          'sentido', 'real_por_unidad', 'escala_propuesta']


def mover(nodo, pub, v, w, segundos, periodo):
    """Publica (v, w) en cmd_vel durante los segundos indicados y después detiene el robot."""
    msg = Twist()
    msg.linear.x, msg.angular.z = float(v), float(w)
    fin = time.monotonic() + segundos
    try:
        while time.monotonic() < fin:
            pub.publish(msg)
            rclpy.spin_once(nodo, timeout_sec=0.0)
            time.sleep(periodo)
    finally:
        parar = Twist()
        for _ in range(5):
            pub.publish(parar)
            time.sleep(0.05)


def pedir_float(texto):
    """Pide un número por teclado hasta que se escriba uno válido."""
    while True:
        r = input(texto).strip().replace(',', '.')
        try:
            return float(r)
        except ValueError:
            print('  Escribe un número (por ejemplo 0.52).')


def main():
    """Mueve el robot con una consigna conocida, pide la distancia o el ángulo medidos y
    calcula la escala de v o de w (con --escribir la guarda en el perfil).
    """
    p = anadir_argumento_perfil(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--modo', choices=['recta', 'giro'], required=True)
    p.add_argument('--consigna', type=float, required=True,
                   help='m/s (recta) o rad/s (giro) que se ENVÍAN por cmd_vel, sin escala')
    p.add_argument('--segundos', type=float, default=5.0)
    p.add_argument('--escribir', action='store_true',
                   help='escribir en el perfil la media de las medidas de este modo')
    args = p.parse_args()
    perfil = cargar_perfil(args.perfil)
    if args.consigna <= 0:
        sys.exit('La consigna debe ser positiva (el sentido del giro se mide).')

    rclpy.init()
    nodo = rclpy.create_node('p3_calibrar_motores')
    pub = nodo.create_publisher(Twist, perfil.topic('topic_cmd_vel'), 10)
    periodo = perfil.seguridad.periodo_reenvio_cmd_vel_s
    time.sleep(1.0)

    if args.modo == 'recta':
        print('Coloca el robot en una recta con al menos {:.1f} m libres y marca su posición.'.format(
            args.consigna * args.segundos * 3))
    else:
        print('Coloca el robot con espacio para girar y marca hacia dónde mira.')
    input('Pulsa Enter para empezar (Ctrl+C para cancelar)...')
    if args.modo == 'recta':
        mover(nodo, pub, args.consigna, 0.0, args.segundos, periodo)
        medida = pedir_float('Distancia recorrida en metros: ')
        real = medida / args.segundos                       # m/s reales
        por_unidad = real / args.consigna
        escala = 1.0 / por_unidad if por_unidad > 0 else float('nan')
        sentido, unidad = '', 'm'
        print('Velocidad real {:.3f} m/s con consigna {:.3f} -> {:.2f}× lo enviado.'.format(
            real, args.consigna, por_unidad))
        print('escala_v propuesta = {:.3f}'.format(escala))
    else:
        mover(nodo, pub, 0.0, args.consigna, args.segundos, periodo)
        grados = pedir_float('Ángulo girado en grados (p. ej. 360 si dio una vuelta): ')
        s = input('¿Hacia dónde giró, visto desde arriba? [i]zquierda / [d]erecha: ').strip().lower()
        sentido = 'izquierda' if s.startswith('i') else 'derecha'
        real = math.radians(grados) / args.segundos         # rad/s reales
        por_unidad = real / args.consigna
        # Convención de la política: w > 0 = izquierda. Si con w > 0 gira a la derecha,
        # la escala es negativa (igual que en el simulador).
        signo = 1.0 if sentido == 'izquierda' else -1.0
        escala = signo / por_unidad if por_unidad > 0 else float('nan')
        unidad = 'grados'
        print('Giro real {:.3f} rad/s hacia la {} con consigna +{:.3f} -> {:.2f}× lo enviado.'.format(
            real, sentido, args.consigna, por_unidad))
        print('escala_w propuesta = {:+.3f}'.format(escala))

    CSV.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not CSV.exists()
    with open(CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if nuevo:
            w.writeheader()
        w.writerow({'fecha': datetime.now().isoformat(timespec='seconds'), 'perfil': perfil.nombre,
                    'modo': args.modo, 'consigna': args.consigna, 'segundos': args.segundos,
                    'medida': medida if args.modo == 'recta' else grados, 'unidad': unidad,
                    'sentido': sentido, 'real_por_unidad': round(por_unidad, 4),
                    'escala_propuesta': round(escala, 4)})
    with open(CSV, encoding='utf-8') as f:
        previas = [float(r['escala_propuesta']) for r in csv.DictReader(f)
                   if r['modo'] == args.modo and r['perfil'] == perfil.nombre]
    media = statistics.fmean(previas)
    print('Medidas de "{}" en {}: {} -> media {:+.3f}{}'.format(
        args.modo, CSV, ', '.join('{:+.3f}'.format(x) for x in previas), media,
        ' (desviación {:.3f})'.format(statistics.pstdev(previas)) if len(previas) > 1 else ''))

    if args.escribir:
        clave = 'escala_v' if args.modo == 'recta' else 'escala_w'
        ruta = perfil.ruta
        copia = ruta.with_suffix('.antes_calibrar_{}.json'.format(datetime.now().strftime('%Y%m%d_%H%M%S')))
        shutil.copy(ruta, copia)
        raw = ruta.read_bytes()
        crlf = b'\r\n' in raw
        datos = json.loads(raw.decode('utf-8'))
        anterior = datos['politica'][clave]
        datos['politica'][clave] = round(media, 4)
        texto = json.dumps(datos, indent=2, ensure_ascii=False) + '\n'
        if crlf:
            texto = texto.replace('\n', '\r\n')
        with open(ruta, 'w', encoding='utf-8', newline='') as f:
            f.write(texto)
        print('{}: politica.{} {} -> {:.4f} (copia del anterior en {})'.format(
            ruta.name, clave, anterior, media, copia.name))

    nodo.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelado.')
