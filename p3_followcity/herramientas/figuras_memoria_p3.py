#!/usr/bin/env python3
"""Figuras y tablas de la memoria de la P3, generadas desde los registros.

Uso (desde p3_followcity):
    python3 herramientas/figuras_memoria_p3.py --salida figuras/memoria

Lee:
  - versiones/*/registros/*entrenamiento*/episodios.csv   (curvas de entrenamiento)
  - versiones/*/registros/*evaluacion*/episodios.csv       (evaluación en simulación)
  - registros/evaluacion/p3_sac_seed2027_evaluacion_C4_*/   (evaluaciones en el robot real)
Las métricas de cada recorrido real (perfil real) se recalculan desde pasos.csv con las mismas
definiciones que recompensa_metricas.py (salida de carril estimada por percepción,
contacto por IR); si existe episodios.csv se usan de él las paradas estimadas.
"""
import argparse
import csv
import glob
import os
from collections import Counter, OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Paleta categórica (orden fijo) y tintas de texto
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']
GRIS = '#666666'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9,
    'axes.labelsize': 8.5, 'legend.fontsize': 7.5, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
    'grid.linewidth': 0.6, 'axes.edgecolor': '#999999', 'xtick.color': '#444444',
    'ytick.color': '#444444', 'axes.titleweight': 'bold'})

# Fases de la transferencia (hora de inicio de cada evaluación real, AAAAMMDD_HHMMSS)
FASES = OrderedDict([
    ('A. v4, IR real\n(07–10/12)', ('20261207_000000', '20261210_142100')),
    ('B. seed2027, IR real\n(10/12)', ('20261210_142100', '20261210_143900')),
    ('C. IR virtual\n(10/12)', ('20261210_143900', '20261211_000000')),
    ('D. Frenar antes, tope IR,\nmóvil largo (11/12)', ('20261211_164000', '20261211_172500')),
    ('E. Móvil corto, memoria,\nHSV (11/12)', ('20261211_173000', '20261212_000000')),
])


def leer(f):
    """Lee un CSV como lista de diccionarios."""
    with open(f, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def num(x, d=0.0):
    """Convierte a float, o devuelve d si no es un número."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def media_movil(x, n=20):
    """Media móvil de los últimos n valores."""
    x = np.asarray(x, float)
    return np.array([x[max(0, i - n + 1):i + 1].mean() for i in range(len(x))])


# ----------------------------------------------------------------------------------
def fig_entrenamiento(base, salida):
    """Figura 1: duración y episodios completados de cada versión de entrenamiento."""
    series = []
    for nombre, patron in [('v1', 'v1'), ('v2', 'v2'), ('v3', 'v3'), ('v4 (ajuste de v3)', 'v4_final')]:
        fs = glob.glob(os.path.join(base, 'versiones', patron, 'registros', '*entrenamiento*', 'episodios.csv'))
        if fs:
            series.append((nombre, leer(fs[0])))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    inicio = 0
    for i, (nombre, r) in enumerate(series):
        dur = [num(x['duracion_s']) for x in r]
        comp = [100.0 * (x['motivo_fin'] == 'completado') for x in r]
        if nombre.startswith('v4'):
            eje = np.arange(301, 301 + len(r))   # continúa a v3
        else:
            eje = np.arange(1, len(r) + 1)
        ax[0].plot(eje, media_movil(dur), color=C[i], lw=1.6, label=nombre)
        ax[1].plot(eje, media_movil(comp), color=C[i], lw=1.6, label=nombre)
    ax[0].axhline(60, color=GRIS, ls='--', lw=0.8); ax[0].axhline(120, color=GRIS, ls='--', lw=0.8)
    ax[0].text(5, 62, 'límite v1–v2 (60 s)', color=GRIS, fontsize=7)
    ax[0].text(5, 112, 'límite v3–v4 (120 s)', color=GRIS, fontsize=7)
    ax[0].set(title='(a) Duración del episodio', xlabel='Episodio de entrenamiento', ylabel='Duración (s), media móvil 20')
    ax[1].set(title='(b) Episodios que llegan al límite', xlabel='Episodio de entrenamiento', ylabel='Completados (%), media móvil 20',
              ylim=(-3, 103))
    ax[1].legend(loc='upper left', frameon=False)
    fig.suptitle('Figura 1. Entrenamiento SAC en simulación (C4, semilla 2026)', fontsize=9, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, 'fig1_entrenamiento.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    filas = []
    for nombre, r in series:
        m = Counter(x['motivo_fin'] for x in r)
        filas.append((nombre, len(r), sum(int(x['pasos']) for x in r), sum(num(x['duracion_s']) for x in r) / 3600, m))
    return filas


# ----------------------------------------------------------------------------------
def metricas_real(d):
    """Métricas por episodio de una evaluación real, desde pasos.csv."""
    pasos = os.path.join(d, 'pasos.csv')
    if not os.path.exists(pasos):
        return []
    r = leer(pasos)
    if not r or r[0].get('perfil') != 'real':
        return []
    epi = {}
    f_ep = os.path.join(d, 'episodios.csv')
    if os.path.exists(f_ep):
        for x in leer(f_ep):
            epi[x['episodio']] = x
    out = []
    prev = None
    for e in sorted({x['episodio'] for x in r}, key=int):
        s = [x for x in r if x['episodio'] == e]
        fuera = [int(num(x['fuera_carril_estimada'])) for x in s]
        cont = [int(num(x['contacto'])) for x in s]
        n = len(s)
        hueco = (num(s[0]['t_s']) - num(prev[-1]['t_s'])) if prev else 99.0
        prev = s
        o = dict(
            hueco_s=hueco, carpeta=os.path.basename(d.rstrip('/')), episodio=e, pasos=n,
            duracion_s=num(s[-1]['t_s']) - num(s[0]['t_s']),  # tiempo entre el primer y el último paso
            motivo=s[-1]['motivo_fin'] or 'cierre',
            fuera_pct=100.0 * sum(fuera) / n,
            salidas=sum(1 for i in range(n) if fuera[i] and (i == 0 or not fuera[i - 1])),
            contactos=sum(1 for i in range(n) if cont[i] and (i == 0 or not cont[i - 1])),
            paradas_sup=None)
        if e in epi:
            o['paradas_sup'] = int(num(epi[e].get('paradas_superadas_estimadas')))
            o['duracion_s'] = num(epi[e].get('duracion_s'), o['duracion_s'])
        out.append(o)
    return out


def fase_de(carpeta):
    """Fase de ajuste (A-E) a la que pertenece una evaluación según su fecha y hora."""
    t = carpeta[-15:]
    for nombre, (a, b) in FASES.items():
        if a <= t < b:
            return nombre
    return None


def recorridos_reales(base):
    """Lista de recorridos reales válidos, con su fase y sus métricas."""
    filas = []
    for d in sorted(glob.glob(os.path.join(base, 'registros', 'evaluacion', 'p3_sac_*_evaluacion_C4_*'))):
        for o in metricas_real(d):
            # Recorrido = episodio que empieza con el seguidor colocado por nosotros. Tras un
            # fallo el programa espera a ver guía y carril; si los ve enseguida (< 3 s) el
            # episodio siguiente arranca sin recolocar y no se cuenta. También se descartan
            # los de < 10 pasos (abortados al arrancar).
            if o['hueco_s'] < 3.0 or o['pasos'] < 10:
                continue
            o['fase'] = fase_de(o['carpeta'])
            if o['fase']:
                filas.append(o)
    return filas


def fig_transferencia(filas, salida):
    """Figura 3: duración, contactos y salidas de carril por fase de ajuste."""
    fases = list(FASES)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8))
    rng = np.random.default_rng(0)
    for i, f in enumerate(fases):
        g = [o for o in filas if o['fase'] == f]
        if not g:
            continue
        dur = np.array([o['duracion_s'] for o in g])
        x = i + rng.uniform(-0.12, 0.12, len(g))
        colores = [C[1] if o['contactos'] else C[0] for o in g]
        ax[0].scatter(x, dur, s=22, c=colores, edgecolor='white', linewidth=0.6, zorder=3)
        ax[0].hlines(dur.mean(), i - 0.28, i + 0.28, color='#191919', lw=1.4, zorder=4)
        pc = 100.0 * np.mean([o['contactos'] > 0 for o in g])
        ax[1].bar(i, pc, width=0.6, color=C[1])
        ax[1].text(i, pc + 2, '%d/%d' % (sum(o['contactos'] > 0 for o in g), len(g)), ha='center', fontsize=7)
        fp = np.mean([o['fuera_pct'] for o in g])
        ax[2].bar(i, fp, width=0.6, color=C[2])
        ax[2].text(i, fp + 1, '%.0f' % fp, ha='center', fontsize=7)
    for a in ax:
        a.set_xticks(range(len(fases)))
        a.set_xticklabels([f.split('.')[0] for f in fases])
        a.set_xlabel('Fase de ajuste')
    ax[0].set(title='(a) Duración de cada recorrido', ylabel='Duración (s)', ylim=(0, 125))
    ax[0].scatter([], [], s=22, c=C[0], label='sin contacto'); ax[0].scatter([], [], s=22, c=C[1], label='con contacto')
    ax[0].plot([], [], color='#191919', lw=1.4, label='media')
    ax[0].legend(frameon=False, loc='upper left', fontsize=6.5)
    ax[1].set(title='(b) Recorridos con contacto', ylabel='Recorridos con contacto (%)', ylim=(0, 115))
    ax[2].set(title='(c) Pasos fuera del carril', ylabel='Pasos fuera de carril (%)\n(estimado por percepción)', ylim=(0, 60))
    fig.suptitle('Figura 3. Robot real, C4: mismas métricas en cada fase de reducción del reality gap',
                 fontsize=9, fontweight='bold', y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, 'fig3_transferencia.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------------
def fig_recorrido(base, carpeta, salida, numero=2):
    """Figura 2: tamaño del guía, IR y velocidad a lo largo de un recorrido real."""
    r = [x for x in leer(os.path.join(base, 'registros', 'evaluacion', carpeta, 'pasos.csv')) if x['episodio'] == '1']
    t = np.array([num(x['t_s']) for x in r]); t = t - t[0]
    tam = np.array([num(x['obs_guia_tamano']) for x in r])
    vis = np.array([num(x['guia_visible']) for x in r])
    ir_o = np.array([num(x['obs_ir_frontal']) for x in r])
    ir_r = np.array([num(x['ir_frontal']) for x in r])
    v = np.array([num(x['cmd_v_enviada_m_s']) for x in r]) / 0.7002   # velocidad real estimada
    val = np.array([num(x['obs_carril_validez']) for x in r])
    mem = np.array([num(x.get('guia_memoria_cerca', 0)) for x in r])
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 4.6), sharex=True)
    def sombrear(a):
        """Sombrea los tramos en que el seguidor está detenido tras el guía."""
        lento = (v < 0.02) & (ir_o >= 0.2)
        i = 0
        while i < len(t):
            if lento[i]:
                j = i
                while j + 1 < len(t) and lento[j + 1]:
                    j += 1
                if t[j] - t[i] >= 1.0:
                    a.axvspan(t[i], t[j], color='#e6e6e6', zorder=0)
                i = j + 1
            else:
                i += 1
    for a in ax:
        sombrear(a)
    ax[0].plot(t, np.where(vis > 0, tam, np.nan), color=C[0], lw=1.4, label='tamaño del guía (visible)')
    ax[0].scatter(t[vis == 0], np.zeros((vis == 0).sum()), s=6, color=C[1], label='guía no visible', zorder=3)
    ax[0].set(ylabel='Tamaño aparente\n(ancho caja / ancho imagen)', ylim=(-0.05, 1.0))
    ax[0].legend(frameon=False, loc='upper right', ncol=2)
    ax[1].plot(t, ir_o, color=C[2], lw=1.4, label='IR que ve la política (virtual, tope 0,25)')
    ax[1].plot(t, ir_r, color=C[4], lw=1.0, label='IR real (sensores)')
    ax[1].set(ylabel='IR frontal\n(0–1)', ylim=(-0.03, 0.4))
    ax[1].legend(frameon=False, loc='upper right', ncol=2)
    ax[2].plot(t, v * 100, color='#191919', lw=1.2, label='velocidad lineal ordenada')
    inval = val <= 0
    ax[2].scatter(t[inval], np.full(inval.sum(), 40), marker='|', s=40, color=C[3], label='carril no válido')
    ax[2].set(ylabel='v (cm/s)', xlabel='Tiempo desde el inicio del recorrido (s)', ylim=(-1, 52))
    ax[2].legend(frameon=False, loc='upper right', ncol=2)
    fig.suptitle('Figura %d. Recorrido real en C4 (%s). Gris: seguidor detenido tras el guía'
                 % (numero, carpeta[-15:]), fontsize=9, fontweight='bold', y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, 'fig2_recorrido_real.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    """Genera las figuras de la memoria y el CSV de recorridos reales."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='.')
    ap.add_argument('--salida', default='figuras/memoria')
    ap.add_argument('--recorrido', default='p3_sac_seed2027_evaluacion_C4_20261211_180634')
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    ent = fig_entrenamiento(a.base, a.salida)
    print('Entrenamiento:')
    for n, ep, p, h, m in ent:
        print('  %-18s %4d ep %6d pasos %.1f h %s' % (n, ep, p, h, dict(m)))
    filas = recorridos_reales(a.base)
    fig_transferencia(filas, a.salida)
    with open(os.path.join(a.salida, 'recorridos_reales.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader(); w.writerows(filas)
    print('Recorridos reales:')
    for o in filas:
        print('  %s %s %5.1f s %-14s fuera %4.1f%% salidas %2d contactos %d paradas %s' % (
            o['fase'].split('.')[0], o['carpeta'][-15:], o['duracion_s'], o['motivo'], o['fuera_pct'],
            o['salidas'], o['contactos'], o['paradas_sup']))
    fig_recorrido(a.base, a.recorrido, a.salida)


if __name__ == '__main__':
    main()
