#!/usr/bin/env python3
"""Etiquetado rápido de las imágenes del guía (formato YOLO, una clase).

No usa ROS: se ejecuta en Windows (fuera del contenedor) con
``pip install opencv-python numpy``. Recorre ``dataset_guia/images`` y para
cada imagen escribe ``dataset_guia/labels/<nombre>.txt``:

  - con guía:  una línea "0 xc yc w h" (normalizado a [0, 1]);
  - sin guía:  fichero vacío (imagen negativa, también sirve para entrenar).

Una imagen sin .txt está SIN ETIQUETAR y no se usa al entrenar.

Caja: el Robobo guía ENTERO (base y móvil), ajustada a lo que se ve. Si
sale cortado por un borde, la caja llega hasta el borde. Hay que hacerlo
igual en todas las imágenes: el tamaño de la caja es la distancia que ve la
política.

Teclas:
  ratón izquierdo (arrastrar)  dibujar la caja (otra vez = rehacerla)
  ratón derecho               borrar la caja dibujada
  Enter o Espacio             guardar y pasar a la siguiente
                              (sin caja = imagen SIN guía)
  n                           marcar SIN guía y pasar a la siguiente
  d                           siguiente sin guardar
  a  o  Retroceso             anterior
  q  o  Esc                   salir (lo guardado queda guardado)

    python herramientas/etiquetar_guia.py                 # empieza en la 1.ª sin etiquetar
    python herramientas/etiquetar_guia.py --revisar       # recorre todas, muestra las cajas
    python herramientas/etiquetar_guia.py --dataset C:/ruta/dataset_guia
"""

import argparse
from pathlib import Path

import cv2

CARPETA_BASE = Path(__file__).resolve().parent.parent
EXTENSIONES = ('.jpg', '.jpeg', '.png')

TECLAS_GUARDAR = {13, 10, 32}
TECLAS_SALIR = {27, ord('q')}
TECLAS_ANTERIOR = {8, ord('a')}


def leer_etiqueta(ruta_txt, ancho, alto):
    """None = sin etiquetar; [] = sin guía; [(x0, y0, x1, y1)] en píxeles."""
    if not ruta_txt.exists():
        return None
    cajas = []
    for linea in ruta_txt.read_text().split('\n'):
        partes = linea.split()
        if len(partes) == 5:
            xc, yc, w, h = (float(v) for v in partes[1:])
            cajas.append(((xc - w / 2) * ancho, (yc - h / 2) * alto,
                          (xc + w / 2) * ancho, (yc + h / 2) * alto))
    return cajas


def escribir_etiqueta(ruta_txt, caja, ancho, alto):
    """Escribe la caja del guía en formato YOLO (clase 0, centro y tamaño normalizados);
    archivo vacío si la imagen no tiene guía.
    """
    if caja is None:
        ruta_txt.write_text('')
        return
    x0, y0, x1, y1 = caja
    x0, x1 = sorted((max(0.0, min(ancho, x0)), max(0.0, min(ancho, x1))))
    y0, y1 = sorted((max(0.0, min(alto, y0)), max(0.0, min(alto, y1))))
    ruta_txt.write_text('0 {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
        (x0 + x1) / 2 / ancho, (y0 + y1) / 2 / alto, (x1 - x0) / ancho, (y1 - y0) / alto))


class Lienzo:
    """Ventana con la imagen escalada y la caja que se está dibujando."""

    def __init__(self, nombre_ventana, alto_ventana):
        """Crea la ventana de OpenCV y registra el ratón para dibujar la caja."""
        self.ventana = nombre_ventana
        self.alto_ventana = alto_ventana
        self.caja = None          # (x0, y0, x1, y1) en píxeles de la imagen original
        self._arrastrando = False
        cv2.namedWindow(self.ventana, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.ventana, self._raton)

    def cargar(self, img, caja):
        """Muestra una imagen (reducida si no cabe) con su caja previa, si la tiene."""
        self.img = img
        self.escala = min(1.0, self.alto_ventana / img.shape[0]) if self.alto_ventana else 1.0
        if self.escala != 1.0:
            self.vista = cv2.resize(img, None, fx=self.escala, fy=self.escala,
                                    interpolation=cv2.INTER_AREA)
        else:
            self.vista = img.copy()
        self.caja = caja

    def _raton(self, evento, x, y, flags, _):
        """Dibuja la caja arrastrando con el botón izquierdo."""
        xo, yo = x / self.escala, y / self.escala
        if evento == cv2.EVENT_LBUTTONDOWN:
            self._arrastrando = True
            self.caja = (xo, yo, xo, yo)
        elif evento == cv2.EVENT_MOUSEMOVE and self._arrastrando:
            self.caja = (self.caja[0], self.caja[1], xo, yo)
        elif evento == cv2.EVENT_LBUTTONUP and self._arrastrando:
            self._arrastrando = False
            self.caja = (self.caja[0], self.caja[1], xo, yo)
            if abs(self.caja[2] - self.caja[0]) < 4 or abs(self.caja[3] - self.caja[1]) < 4:
                self.caja = None  # clic sin arrastrar
        elif evento == cv2.EVENT_RBUTTONDOWN:
            self.caja = None

    def dibujar(self, texto, estado):
        """Pinta la imagen con la caja y el estado de la etiqueta."""
        vista = self.vista.copy()
        if self.caja is not None:
            x0, y0, x1, y1 = (int(round(v * self.escala)) for v in self.caja)
            cv2.rectangle(vista, (x0, y0), (x1, y1), (0, 255, 0), 2)
        color = {'sin etiquetar': (0, 165, 255), 'SIN guia': (255, 0, 255)}.get(estado, (0, 255, 0))
        for i, linea in enumerate((texto, estado)):
            pos = (8, 22 + 22 * i)
            cv2.putText(vista, linea, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(vista, linea, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        cv2.imshow(self.ventana, vista)


def main():
    """Recorre el dataset y permite etiquetar cada imagen con el ratón y el teclado."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default=str(CARPETA_BASE / 'dataset_guia'))
    parser.add_argument('--revisar', action='store_true',
                        help='empezar por la primera imagen aunque ya esté etiquetada')
    parser.add_argument('--alto-ventana', type=int, default=800,
                        help='px de alto de la ventana (las imágenes son 480x640)')
    args = parser.parse_args()

    carpeta = Path(args.dataset)
    imagenes = sorted(p for p in (carpeta / 'images').iterdir()
                      if p.suffix.lower() in EXTENSIONES)
    if not imagenes:
        raise SystemExit('No hay imágenes en {}'.format(carpeta / 'images'))
    (carpeta / 'labels').mkdir(exist_ok=True)
    (carpeta / 'classes.txt').write_text('guia\n')

    def ruta_txt(img):
        """Archivo de etiqueta YOLO de una imagen."""
        return carpeta / 'labels' / (img.stem + '.txt')

    i = 0
    if not args.revisar:
        pendientes = [k for k, p in enumerate(imagenes) if not ruta_txt(p).exists()]
        i = pendientes[0] if pendientes else 0
    lienzo = Lienzo('etiquetar_guia (Enter guardar, n sin guia, a/d mover, q salir)',
                    args.alto_ventana)

    while 0 <= i < len(imagenes):
        ruta = imagenes[i]
        img = cv2.imread(str(ruta))
        if img is None:
            print('No se puede leer', ruta)
            i += 1
            continue
        alto, ancho = img.shape[:2]
        previa = leer_etiqueta(ruta_txt(ruta), ancho, alto)
        lienzo.cargar(img, previa[0] if previa else None)
        hechas = sum(1 for p in imagenes if ruta_txt(p).exists())
        while True:
            if previa is None:
                estado = 'sin etiquetar'
            elif not previa and lienzo.caja is None:
                estado = 'SIN guia'
            else:
                estado = 'con caja'
            lienzo.dibujar('{}/{}  ({} etiquetadas)  {}'.format(
                i + 1, len(imagenes), hechas, ruta.name), estado)
            tecla = cv2.waitKey(30) & 0xFF
            if tecla == 255:
                if cv2.getWindowProperty(lienzo.ventana, cv2.WND_PROP_VISIBLE) < 1:
                    i = len(imagenes)   # ventana cerrada con la X
                    break
                continue
            if tecla in TECLAS_GUARDAR:
                escribir_etiqueta(ruta_txt(ruta), lienzo.caja, ancho, alto)
                i += 1
                break
            if tecla == ord('n'):
                escribir_etiqueta(ruta_txt(ruta), None, ancho, alto)
                i += 1
                break
            if tecla == ord('d'):
                i += 1
                break
            if tecla in TECLAS_ANTERIOR:
                i = max(0, i - 1)
                break
            if tecla in TECLAS_SALIR:
                i = len(imagenes)
                break
    cv2.destroyAllWindows()

    con = sum(1 for p in imagenes if leer_etiqueta(ruta_txt(p), 1, 1))
    sin = sum(1 for p in imagenes if leer_etiqueta(ruta_txt(p), 1, 1) == [])
    print('Imágenes: {}  con guía: {}  sin guía: {}  sin etiquetar: {}'.format(
        len(imagenes), con, sin, len(imagenes) - con - sin))


if __name__ == '__main__':
    main()
