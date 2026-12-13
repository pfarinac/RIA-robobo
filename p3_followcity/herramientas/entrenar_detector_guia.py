#!/usr/bin/env python3
"""Entrena el detector del guía (YOLOv8n, una clase) con dataset_guia/.

Usa las imágenes etiquetadas con etiquetar_guia.py (las que tienen .txt en
labels/; un .txt vacío es una imagen sin guía). Las imágenes se capturan
seguidas y las vecinas son casi iguales, así que la validación se separa por
bloques de imágenes consecutivas y no al azar: si no, la validación saldría
optimista.

    pip install ultralytics          (en el contenedor: --break-system-packages)
    python3 herramientas/entrenar_detector_guia.py
    python3 herramientas/entrenar_detector_guia.py --epochs 80 --imgsz 320

El mejor modelo se copia a ``modelos/detector_guia.pt`` (lo que usa
``guia.cnn_modelo`` del perfil real) y el informe de ultralytics (curvas,
matriz de confusión, ejemplos de validación) queda en
``registros/detector_guia/<fecha>/``, útil para la memoria.

Si se cambia --imgsz, poner el mismo valor en ``guia.cnn_imgsz``.
"""

import argparse
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

CARPETA_BASE = Path(__file__).resolve().parent.parent
EXTENSIONES = ('.jpg', '.jpeg', '.png')


def repartir(etiquetadas, frac_val, bloque, semilla):
    """Separa en entrenamiento y validación por bloques de imágenes seguidas."""
    por_prefijo = {}
    for ruta in sorted(etiquetadas):
        prefijo = ruta.stem.rsplit('_', 1)[0]   # misma sesión de captura
        por_prefijo.setdefault(prefijo, []).append(ruta)
    bloques = []
    for rutas in por_prefijo.values():
        bloques += [rutas[i:i + bloque] for i in range(0, len(rutas), bloque)]
    rng = random.Random(semilla)
    rng.shuffle(bloques)
    n_val = max(1, round(len(bloques) * frac_val))
    val = [r for b in bloques[:n_val] for r in b]
    entreno = [r for b in bloques[n_val:] for r in b]
    return entreno, val


def main():
    """Separa la validación por bloques de imágenes consecutivas, entrena la YOLOv8 y
    copia el mejor modelo a modelos/detector_guia.pt con un resumen de sus métricas.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default=str(CARPETA_BASE / 'dataset_guia'))
    parser.add_argument('--base', default='yolov8n.pt',
                        help='pesos de partida (se descargan la primera vez)')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--paciencia', type=int, default=20,
                        help='epochs sin mejora antes de parar')
    parser.add_argument('--val', type=float, default=0.15, help='fracción de validación')
    parser.add_argument('--bloque', type=int, default=8,
                        help='imágenes consecutivas que van juntas a train o val')
    parser.add_argument('--semilla', type=int, default=0)
    parser.add_argument('--dispositivo', default='cpu', help="'cpu' o '0' (GPU)")
    parser.add_argument('--salida', default=str(CARPETA_BASE / 'modelos' / 'detector_guia.pt'))
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit('Falta ultralytics: pip install ultralytics '
                 '(en el contenedor añadir --break-system-packages)')

    carpeta = Path(args.dataset).resolve()
    imagenes = [p for p in (carpeta / 'images').iterdir() if p.suffix.lower() in EXTENSIONES]
    etiquetadas = [p for p in imagenes if (carpeta / 'labels' / (p.stem + '.txt')).exists()]
    positivas = [p for p in etiquetadas
                 if (carpeta / 'labels' / (p.stem + '.txt')).read_text().strip()]
    print('Imágenes: {}  etiquetadas: {}  con guía: {}  sin guía: {}  sin etiquetar: {}'.format(
        len(imagenes), len(etiquetadas), len(positivas), len(etiquetadas) - len(positivas),
        len(imagenes) - len(etiquetadas)))
    if len(positivas) < 30:
        sys.exit('Hacen falta más imágenes con guía etiquetadas (mínimo 30, mejor 200+).')
    if len(positivas) < 150:
        print('AVISO: con menos de ~150 imágenes con guía el detector puede fallar en '
              'situaciones que no ha visto.')

    entreno, val = repartir(etiquetadas, args.val, args.bloque, args.semilla)
    (carpeta / 'train.txt').write_text('\n'.join(str(p) for p in entreno) + '\n')
    (carpeta / 'val.txt').write_text('\n'.join(str(p) for p in val) + '\n')
    yaml = carpeta / 'data.yaml'
    yaml.write_text('path: {}\ntrain: {}\nval: {}\nnames:\n  0: guia\n'.format(
        carpeta.as_posix(), (carpeta / 'train.txt').as_posix(), (carpeta / 'val.txt').as_posix()))
    print('Entrenamiento: {} imágenes, validación: {}'.format(len(entreno), len(val)))

    proyecto = CARPETA_BASE / 'registros' / 'detector_guia'
    nombre = datetime.now().strftime('%Y%m%d_%H%M%S')
    modelo = YOLO(args.base)
    modelo.train(
        data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.paciencia, device=args.dispositivo, workers=0, seed=args.semilla,
        project=str(proyecto), name=nombre, exist_ok=False, plots=True, verbose=False,
        # Aumentos: el guía es simétrico (volteo horizontal sí); sin rotaciones,
        # la cámara va fija. Variación de color y escala por la luz del laboratorio.
        fliplr=0.5, degrees=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, scale=0.4, translate=0.1)

    carpeta_run = Path(modelo.trainer.save_dir)
    mejor = carpeta_run / 'weights' / 'best.pt'
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mejor, salida)

    metricas = YOLO(str(salida)).val(data=str(yaml), imgsz=args.imgsz, device=args.dispositivo,
                                     workers=0, plots=False, verbose=False)
    resumen = {
        'fecha': nombre, 'imagenes_entrenamiento': len(entreno), 'imagenes_validacion': len(val),
        'con_guia': len(positivas), 'sin_guia': len(etiquetadas) - len(positivas),
        'epochs': args.epochs, 'imgsz': args.imgsz, 'base': args.base,
        'precision': round(float(metricas.box.mp), 4),
        'recall': round(float(metricas.box.mr), 4),
        'mAP50': round(float(metricas.box.map50), 4),
        'mAP50_95': round(float(metricas.box.map), 4),
        'modelo': str(salida),
    }
    (carpeta_run / 'resumen.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print('\nModelo guardado en {}'.format(salida))
    print('Validación: precisión {precision}  recall {recall}  mAP50 {mAP50}  '
          'mAP50-95 {mAP50_95}'.format(**resumen))
    print('Informe y gráficas en {}'.format(carpeta_run))
    if resumen['mAP50'] < 0.8:
        print('AVISO: mAP50 bajo. Revisa las etiquetas (etiquetar_guia.py --revisar) '
              'y añade imágenes de las situaciones que falle.')


if __name__ == '__main__':
    main()
