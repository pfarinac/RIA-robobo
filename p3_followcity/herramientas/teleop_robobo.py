#!/usr/bin/env python3
"""
Control remoto del Robobo desde el navegador (portátil o móvil).

El script se conecta al robot con robobopy y abre una pequeña página web.
Se maneja desde el navegador del portátil (teclado o ratón) o desde el móvil
(joystick táctil), con la imagen de la cámara del robot si se quiere.

Instalación (una vez):
    pip install robobopy robobopy-videostream opencv-python numpy

Uso:
    python teleop_robobo.py --ip 10.113.26.150
    python teleop_robobo.py --ip 10.113.26.150 --sin-video     # sin cámara
    python teleop_robobo.py --simulado                         # sin robot, para probar

Después:
    - En el portátil: abrir http://localhost:8000
    - En el móvil: abrir la dirección http://<IP del portátil>:8000 que se
      muestra al arrancar. El móvil y el portátil tienen que estar en la misma
      red wifi (la del robot sirve).

La página principal tiene dos botones: mantener pulsado el izquierdo avanza girando
a la izquierda, el derecho avanza girando a la derecha, y los dos a la vez avanza
recto. Al soltar, se para. En el portátil hacen lo mismo las flechas izquierda y
derecha (o A y D); la flecha arriba (o W) avanza recto.
En http://.../joystick hay un control completo con joystick (también marcha atrás
y giro sobre sí mismo).
Seguridad: si la página deja de enviar órdenes durante medio segundo (se suelta
el joystick, se cierra la página, se corta la wifi), el robot se para solo.
Ctrl+C en el terminal para terminar.
"""
import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PARADA_SIN_ORDENES_S = 0.5      # el robot se para si no llegan órdenes en este tiempo


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------
class Robot:
    """Envoltorio de robobopy: una sola orden a la vez y parada automática."""

    def __init__(self, rob):
        """Envuelve el robot de robobopy y arranca el hilo de seguridad."""
        self.rob = rob
        self.cerrojo = threading.Lock()
        self.ultima_orden = 0.0
        self.ruedas = (0, 0)
        threading.Thread(target=self._vigilar, daemon=True).start()

    def mover(self, izq, der):
        """Velocidad de cada rueda (-100 a 100); solo envía la orden si cambia."""
        izq, der = int(max(-100, min(100, izq))), int(max(-100, min(100, der)))
        with self.cerrojo:
            self.ultima_orden = time.monotonic()
            if (izq, der) != self.ruedas:
                if izq == 0 and der == 0:
                    self.rob.stopMotors()
                else:
                    self.rob.moveWheels(der, izq)      # robobopy: derecha primero
                self.ruedas = (izq, der)

    def parar(self):
        """Detiene los motores."""
        with self.cerrojo:
            self.rob.stopMotors()
            self.ruedas = (0, 0)

    def pan(self, grados):
        """Mueve el pan a los grados indicados (limitado a ±160)."""
        with self.cerrojo:
            self.rob.movePanTo(int(max(-160, min(160, grados))), 40, False)

    def tilt(self, grados):
        """Mueve el tilt a los grados indicados (limitado a 5-105)."""
        with self.cerrojo:
            self.rob.moveTiltTo(int(max(5, min(105, grados))), 40, False)

    def bateria(self):
        """Nivel de batería de la base y del teléfono (diccionario vacío si falla)."""
        with self.cerrojo:
            try:
                return {'base': self.rob.readBatteryLevel('base'),
                        'telefono': self.rob.readBatteryLevel('phone')}
            except Exception:
                return {}

    def _vigilar(self):
        # Para el robot si la página deja de mandar órdenes.
        """Hilo de seguridad: para el robot si dejan de llegar órdenes."""
        while True:
            time.sleep(0.1)
            if self.ruedas != (0, 0) and time.monotonic() - self.ultima_orden > PARADA_SIN_ORDENES_S:
                self.parar()


class RobotSimulado:
    """Sustituye a robobopy para probar la página sin robot."""
    def moveWheels(self, r, l): print('ruedas  izq {:4d}  der {:4d}'.format(l, r))
    def stopMotors(self): print('parar')
    def movePanTo(self, g, v, wait=True): print('pan', g)
    def moveTiltTo(self, g, v, wait=True): print('tilt', g)
    def readBatteryLevel(self, d): return 87


class Camara:
    """Última imagen de la cámara del robot, en JPEG."""

    def __init__(self, video):
        """video: flujo de vídeo de robobopy."""
        self.video = video

    def jpeg(self):
        """Última imagen de la cámara en JPEG (reducida a 480 px de ancho)."""
        import cv2
        img = self.video.getImage()
        if img is None:
            return None
        h, w = img.shape[:2]
        if w > 480:                                     # más pequeña: llega antes al móvil
            img = cv2.resize(img, (480, int(h * 480 / w)))
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return buf.tobytes() if ok else None


class CamaraSimulada:
    """Cámara falsa para probar la página sin robot."""
    def jpeg(self):
        """Imagen sintética en JPEG."""
        try:
            import cv2
            import numpy as np
        except ImportError:
            return None
        img = np.full((240, 320, 3), 60, np.uint8)
        cv2.putText(img, time.strftime('%H:%M:%S'), (70, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 230), 2)
        return cv2.imencode('.jpg', img)[1].tobytes()


# ---------------------------------------------------------------------------
# Página web
# ---------------------------------------------------------------------------
PAGINA_BOTONES = r"""<!doctype html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>Robobo · control remoto</title>
<style>
:root { --fondo:#f4f4f2; --panel:#fff; --texto:#1d1d1b; --suave:#6b6b66; --borde:#d9d9d4;
        --acento:#2563eb; --pulsado:#1e40af; }
@media (prefers-color-scheme: dark) {
  :root { --fondo:#151514; --panel:#22221f; --texto:#ecece8; --suave:#a3a39c; --borde:#3a3a35;
          --acento:#3b82f6; --pulsado:#93c5fd; } }
* { box-sizing:border-box; }
html, body { height:100%; }
body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--fondo);
       color:var(--texto); -webkit-user-select:none; user-select:none; touch-action:none;
       -webkit-touch-callout:none; }
main { max-width:720px; margin:0 auto; padding:10px 16px; min-height:100%;
       display:flex; flex-direction:column; gap:10px; }
header { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
h1 { font-size:17px; margin:0; }
#estado { font-size:12px; color:var(--suave); text-align:right; }
#video { width:100%; max-height:32vh; object-fit:contain; background:#000; border-radius:10px; }
.botones { flex:1; min-height:160px; display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.boton { border:none; border-radius:18px; background:var(--acento); color:#fff; font:inherit;
         font-size:20px; font-weight:600; display:flex; flex-direction:column; align-items:center;
         justify-content:center; gap:6px; touch-action:none; }
.boton span { font-size:48px; line-height:1; }
.boton.activo { background:var(--pulsado); color:var(--fondo); }
#accion { text-align:center; font-size:15px; min-height:1.3em; }
.fila { display:flex; gap:10px; align-items:center; }
.fila label { font-size:13px; color:var(--suave); min-width:82px; }
.fila input { flex:1; }
.fila output { min-width:38px; text-align:right; font-variant-numeric:tabular-nums; }
footer { font-size:12px; color:var(--suave); text-align:center; }
footer a { color:var(--suave); }
</style></head>
<body><main>
<header><h1>Robobo · control remoto</h1><span id="estado">conectando…</span></header>
<img id="video" alt="cámara del robot">
<div id="accion">Mantén pulsado un botón para avanzar</div>
<div class="botones">
  <button class="boton" id="izq"><span>&#8630;</span>Izquierda</button>
  <button class="boton" id="der"><span>&#8631;</span>Derecha</button>
</div>
<div class="fila"><label for="vel">Velocidad</label><input id="vel" type="range" min="10" max="80" value="30"><output id="vel-v">30</output></div>
<div class="fila"><label for="curva">Giro</label><input id="curva" type="range" min="10" max="100" value="60"><output id="curva-v">60 %</output></div>
<div class="fila" id="fila-tilt"><label for="tilt">Cámara</label><input id="tilt" type="range" min="5" max="105" value="75"><output id="tilt-v">75°</output></div>
<footer>Los dos a la vez: recto. Al soltar, se para. Portátil: flechas ← → (↑ recto).
  · <a href="/joystick">control con joystick</a></footer>
</main>
<script>
const $ = id => document.getElementById(id);
const pulsado = {izq:false, der:false};
function enviar(ruta) { return fetch(ruta, {cache:'no-store'}).catch(() => { $('estado').textContent = 'sin conexión con el portátil'; }); }

function actualizar() {
  $('izq').classList.toggle('activo', pulsado.izq);
  $('der').classList.toggle('activo', pulsado.der);
  $('accion').textContent = pulsado.izq && pulsado.der ? 'Recto'
    : pulsado.izq ? 'Girando a la izquierda' : pulsado.der ? 'Girando a la derecha'
    : 'Mantén pulsado un botón para avanzar';
  if (!pulsado.izq && !pulsado.der) enviar('/parar');
}
// Cada botón sigue su propio dedo, así se pueden pulsar los dos a la vez.
for (const lado of ['izq', 'der']) {
  const b = $(lado);
  b.addEventListener('pointerdown', ev => {
    try { b.setPointerCapture(ev.pointerId); } catch (e) {}
    pulsado[lado] = true; actualizar(); ev.preventDefault(); });
  for (const fin of ['pointerup', 'pointercancel'])
    b.addEventListener(fin, () => { if (pulsado[lado]) { pulsado[lado] = false; actualizar(); } });
  b.addEventListener('contextmenu', ev => ev.preventDefault());
}
// Teclado del portátil
const TECLAS = {ArrowLeft:['izq'], a:['izq'], A:['izq'], ArrowRight:['der'], d:['der'], D:['der'],
                ArrowUp:['izq','der'], w:['izq','der'], W:['izq','der']};
addEventListener('keydown', ev => { const t = TECLAS[ev.key]; if (!t) return;
  ev.preventDefault(); if (ev.repeat) return; t.forEach(l => pulsado[l] = true); actualizar(); });
addEventListener('keyup', ev => { const t = TECLAS[ev.key]; if (!t) return;
  t.forEach(l => pulsado[l] = false); actualizar(); });
addEventListener('blur', () => { pulsado.izq = pulsado.der = false; actualizar(); });

$('vel').oninput = () => { $('vel-v').textContent = $('vel').value; };
$('curva').oninput = () => { $('curva-v').textContent = $('curva').value + ' %'; };
$('tilt').oninput = () => { $('tilt-v').textContent = $('tilt').value + '°'; };
$('tilt').onchange = () => enviar('/tilt?g=' + $('tilt').value);

// Mientras haya un botón pulsado se repite la orden; si deja de llegar, el robot se para solo.
setInterval(() => {
  if (!pulsado.izq && !pulsado.der) return;
  const v = +$('vel').value, k = +$('curva').value / 100;
  let izq = v, der = v;                       // los dos: recto
  if (pulsado.izq && !pulsado.der) izq = v * (1 - k);   // frena la rueda de dentro
  if (pulsado.der && !pulsado.izq) der = v * (1 - k);
  enviar('/mover?izq=' + Math.round(izq) + '&der=' + Math.round(der));
}, 150);

async function estado() {
  try {
    const r = await (await fetch('/estado', {cache:'no-store'})).json();
    $('estado').textContent = 'conectado' + (r.base != null ? ' · batería ' + r.base + ' % / ' + r.telefono + ' %' : '');
    if (!r.video) { $('video').style.display = 'none'; $('fila-tilt').style.display = 'none'; }
  } catch (e) { $('estado').textContent = 'sin conexión con el portátil'; }
}
$('video').src = '/video';
estado(); setInterval(estado, 10000);
</script></body></html>
"""


PAGINA_JOYSTICK = r"""<!doctype html>
<html lang="es"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>Robobo · control remoto</title>
<style>
:root { --fondo:#f4f4f2; --panel:#fff; --texto:#1d1d1b; --suave:#6b6b66; --borde:#d9d9d4;
        --acento:#2563eb; --peligro:#dc2626; }
@media (prefers-color-scheme: dark) {
  :root { --fondo:#151514; --panel:#22221f; --texto:#ecece8; --suave:#a3a39c; --borde:#3a3a35;
          --acento:#60a5fa; --peligro:#f87171; } }
* { box-sizing:border-box; }
body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--fondo);
       color:var(--texto); -webkit-user-select:none; user-select:none; touch-action:none; }
main { max-width:900px; margin:0 auto; padding:12px 16px; display:grid; gap:12px;
       grid-template-columns:1fr; }
@media (min-width:760px) { main { grid-template-columns:1fr 1fr; } }
header { display:flex; justify-content:space-between; align-items:baseline; gap:8px;
         grid-column:1/-1; }
h1 { font-size:18px; margin:0; }
#estado { font-size:13px; color:var(--suave); }
.panel { background:var(--panel); border:1px solid var(--borde); border-radius:12px; padding:12px; }
#video { width:100%; border-radius:8px; background:#000; display:block; aspect-ratio:4/3; object-fit:contain; max-height:30vh; }
#pad { position:relative; width:100%; max-width:min(320px, 40vh); aspect-ratio:1; margin:0 auto;
       border-radius:50%; border:2px solid var(--borde); background:var(--fondo); touch-action:none; }
#mando { position:absolute; width:28%; height:28%; left:36%; top:36%; border-radius:50%;
         background:var(--acento); opacity:.9; pointer-events:none; }
.fila { display:flex; gap:8px; align-items:center; margin-top:10px; flex-wrap:wrap; }
.fila label { font-size:13px; color:var(--suave); min-width:70px; }
input[type=range] { flex:1; }
button { font:inherit; padding:10px 14px; border-radius:8px; border:1px solid var(--borde);
         background:var(--panel); color:var(--texto); }
#parar { width:100%; margin-top:10px; padding:14px; font-weight:600; background:var(--peligro);
         color:#fff; border:none; }
.ayuda { font-size:12px; color:var(--suave); margin-top:8px; }
</style></head>
<body><main>
<header><h1>Robobo · control remoto</h1><span id="estado">conectando…</span></header>

<section class="panel" id="panel-video">
  <img id="video" alt="cámara del robot">
  <div class="fila"><label>Tilt</label>
    <input id="tilt" type="range" min="5" max="105" value="75">
    <span id="tilt-v">75°</span></div>
  <div class="fila"><label>Pan</label>
    <input id="pan" type="range" min="-160" max="160" value="0">
    <span id="pan-v">0°</span></div>
</section>

<section class="panel">
  <div id="pad"><div id="mando"></div></div>
  <div class="fila"><label>Velocidad</label>
    <input id="vel" type="range" min="10" max="100" value="40">
    <span id="vel-v">40</span></div>
  <button id="parar">PARAR</button>
  <div class="ayuda">Arrastra el círculo, o usa las flechas / WASD. Espacio para. Al soltar, el robot se detiene. · <a href="/" style="color:inherit">control con dos botones</a></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
let x = 0, y = 0, activo = false, teclas = new Set();

function enviar(ruta) { return fetch(ruta, {cache:'no-store'}).catch(() => { $('estado').textContent = 'sin conexión con el portátil'; }); }

// Joystick: arriba avanza, a los lados gira.
const pad = $('pad'), mando = $('mando');
function posicion(ev) {
  const r = pad.getBoundingClientRect();
  let dx = (ev.clientX - r.left) / r.width * 2 - 1, dy = (ev.clientY - r.top) / r.height * 2 - 1;
  const n = Math.hypot(dx, dy); if (n > 1) { dx /= n; dy /= n; }
  x = dx; y = -dy;
  mando.style.left = (36 + dx * 36) + '%'; mando.style.top = (36 + dy * 36) + '%';
}
function soltar() { activo = false; x = y = 0; mando.style.left = mando.style.top = '36%'; enviar('/parar'); }
pad.addEventListener('pointerdown', ev => { activo = true; pad.setPointerCapture(ev.pointerId); posicion(ev); });
pad.addEventListener('pointermove', ev => { if (activo) posicion(ev); });
pad.addEventListener('pointerup', soltar);
pad.addEventListener('pointercancel', soltar);

// Teclado
const MAPA = {ArrowUp:'u', w:'u', W:'u', ArrowDown:'d', s:'d', S:'d', ArrowLeft:'l', a:'l', A:'l', ArrowRight:'r', d:'r', D:'r'};
addEventListener('keydown', ev => {
  if (ev.key === ' ') { teclas.clear(); soltar(); ev.preventDefault(); return; }
  if (ev.key === '+') { $('vel').value = +$('vel').value + 10; $('vel').oninput(); }
  if (ev.key === '-') { $('vel').value = +$('vel').value - 10; $('vel').oninput(); }
  if (MAPA[ev.key]) { teclas.add(MAPA[ev.key]); ev.preventDefault(); }
});
addEventListener('keyup', ev => {
  if (MAPA[ev.key]) { teclas.delete(MAPA[ev.key]); if (!teclas.size && !activo) soltar(); }
});
addEventListener('blur', () => { teclas.clear(); soltar(); });

$('vel').oninput = () => { $('vel-v').textContent = $('vel').value; };
$('parar').onclick = () => { teclas.clear(); soltar(); };
for (const eje of ['tilt', 'pan']) {
  $(eje).oninput = () => { $(eje + '-v').textContent = $(eje).value + '°'; };
  $(eje).onchange = () => enviar('/' + eje + '?g=' + $(eje).value);
}

// Mientras se mantiene pulsado, se repite la orden: si deja de llegar, el robot se para solo.
setInterval(() => {
  let ox = x, oy = y;
  if (teclas.size) { oy = (teclas.has('u') ? 1 : 0) - (teclas.has('d') ? 1 : 0);
                     ox = (teclas.has('r') ? 1 : 0) - (teclas.has('l') ? 1 : 0); }
  if (!activo && !teclas.size) return;
  const v = +$('vel').value, base = oy * v, giro = ox * v * (oy === 0 ? 0.8 : 0.5);
  enviar('/mover?izq=' + Math.round(base + giro) + '&der=' + Math.round(base - giro));
}, 150);

// Estado y vídeo
async function estado() {
  try {
    const r = await (await fetch('/estado', {cache:'no-store'})).json();
    $('estado').textContent = 'conectado' + (r.base != null ? ' · batería base ' + r.base + ' % · móvil ' + r.telefono + ' %' : '');
    if (!r.video) $('panel-video').querySelector('#video').style.display = 'none';
  } catch (e) { $('estado').textContent = 'sin conexión con el portátil'; }
}
$('video').src = '/video';
estado(); setInterval(estado, 10000);
</script></body></html>
"""


def crear_manejador(robot, camara):
    """Crea el manejador HTTP de la página de control con el robot y la cámara dados."""
    class Manejador(BaseHTTPRequestHandler):
        """Servidor de la página de botones/joystick, las órdenes y el vídeo MJPEG."""
        def log_message(self, *args):          # sin una línea por petición
            pass

        def _responder(self, codigo, tipo, cuerpo):
            """Envía una respuesta HTTP completa."""
            self.send_response(codigo)
            self.send_header('Content-Type', tipo)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            """Atiende la página, las órdenes de movimiento, pan/tilt, batería y vídeo."""
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == '/':
                    self._responder(200, 'text/html; charset=utf-8', PAGINA_BOTONES.encode('utf-8'))
                elif url.path == '/joystick':
                    self._responder(200, 'text/html; charset=utf-8', PAGINA_JOYSTICK.encode('utf-8'))
                elif url.path == '/mover':
                    robot.mover(float(q.get('izq', 0)), float(q.get('der', 0)))
                    self._responder(200, 'text/plain', b'ok')
                elif url.path == '/parar':
                    robot.parar()
                    self._responder(200, 'text/plain', b'ok')
                elif url.path in ('/tilt', '/pan'):
                    getattr(robot, url.path[1:])(float(q.get('g', 0)))
                    self._responder(200, 'text/plain', b'ok')
                elif url.path == '/estado':
                    datos = dict(robot.bateria(), video=camara is not None)
                    self._responder(200, 'application/json', json.dumps(datos).encode())
                elif url.path == '/video' and camara is not None:
                    self._video()
                else:
                    self._responder(404, 'text/plain', b'no existe')
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError:
                self._responder(400, 'text/plain', b'valor no valido')

        def _video(self):
            # MJPEG: el navegador muestra cada imagen nueva en la misma etiqueta <img>.
            """Emite la cámara como MJPEG mientras el navegador siga conectado."""
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=imagen')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            while True:
                jpg = camara.jpeg()
                if jpg:
                    self.wfile.write(b'--imagen\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                time.sleep(0.1)                        # unas 10 imágenes por segundo

    return Manejador


def ip_local():
    # IP del portátil en la red (no envía nada: sólo pregunta qué interfaz usaría).
    """IP del ordenador en la red local."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


def main():
    """Conecta con el Robobo y sirve la página de control en el navegador."""
    ap = argparse.ArgumentParser(description='Control remoto del Robobo desde el navegador.')
    ap.add_argument('--ip', help='IP que muestra la app de Robobo')
    ap.add_argument('--puerto', type=int, default=8000, help='puerto de la página (8000)')
    ap.add_argument('--sin-video', action='store_true', help='no mostrar la cámara del robot')
    ap.add_argument('--simulado', action='store_true', help='sin robot, para probar la página')
    a = ap.parse_args()
    if not a.ip and not a.simulado:
        ap.error('falta --ip (o --simulado)')

    rob, video = None, None
    if a.simulado:
        robot = Robot(RobotSimulado())
        camara = None if a.sin_video else CamaraSimulada()
    else:
        from robobopy.Robobo import Robobo
        rob = Robobo(a.ip)
        rob.connect()
        robot = Robot(rob)
        camara = None
        if not a.sin_video:
            from robobopy_videostream.RoboboVideo import RoboboVideo
            rob.startCamera()            # antes que el vídeo: si no, getImage se queda esperando
            rob.startStream()
            video = RoboboVideo(a.ip)
            video.connect()
            camara = Camara(video)

    servidor = ThreadingHTTPServer(('0.0.0.0', a.puerto), crear_manejador(robot, camara))
    servidor.daemon_threads = True
    print('\nControl remoto listo:')
    print('  en este portátil:  http://localhost:{}'.format(a.puerto))
    print('  desde el móvil:    http://{}:{}   (misma wifi)'.format(ip_local(), a.puerto))
    print('Ctrl+C para terminar.\n')
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        robot.parar()
        servidor.server_close()
        if video is not None:
            try:
                video.disconnect()
                rob.stopStream()
            except Exception:
                pass
        if rob is not None:
            rob.disconnect()
        print('robot parado y desconectado')


if __name__ == '__main__':
    main()
