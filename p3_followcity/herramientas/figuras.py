#!/usr/bin/env python3
"""Parte 6: figuras y tabla de resultados para la memoria.

Lee los registros (episodios.csv y pasos.csv) de los entrenamientos y
evaluaciones listados en ``herramientas/figuras_config.json`` y genera en
``figuras/``:

  fig1_curvas_aprendizaje.(png|pdf)  duración y % de episodios completados
                                     (media móvil) por versión
  fig2_motivos_fin.(png|pdf)         cómo terminan los episodios de
                                     entrenamiento, por bloques de 50
  fig3_evaluacion.(png|pdf)          comparación de las evaluaciones
                                     (controlador a mano y versiones de SAC)
  fig4_recorrido_ejemplo.(png|pdf)   un recorrido de evaluación: separación y
                                     velocidades, con las paradas del guía
  tabla_resultados.md / .csv         métricas de evaluación por versión
  tabla_entrenamiento.md             episodios, pasos y horas de cada versión

No necesita ROS ni el simulador: solo los CSV. Uso, desde p3_followcity:

    python3 herramientas/figuras.py
    python3 herramientas/figuras.py --config otra_config.json --salida figuras_v2

Los colores siguen una paleta categórica validada para daltonismo (orden fijo:
el mismo color es siempre la misma versión o el mismo motivo de fin).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CARPETA = Path(__file__).resolve().parent.parent

# Paleta (orden fijo, nunca ciclado). Texto en tintas de texto, nunca del color de la serie.
SERIE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
REFERENCIA = '#8c8c8c'          # controlador a mano / límites (gris, no es una serie)
TEXTO, TEXTO_2, REJILLA = '#191919', '#666666', '#e6e6e6'

MOTIVOS = [  # orden fijo de apilado = orden de la paleta
    ('completado', 'Completado'),
    ('carril_perdido', 'Carril perdido'),
    ('guia_lejos', 'Guía lejos (> 0,90 m)'),
    ('guia_perdido', 'Guía sin ver (> 3 s)'),
    ('contacto', 'Contacto'),
]
IGNORAR_MOTIVOS = {'cambio_de_modo', 'reinicio', 'interrumpido'}


# ----------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------
def leer_csv(ruta):
    """Lee un CSV como lista de diccionarios."""
    with open(ruta, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def num(fila, clave, defecto=float('nan')):
    """Valor numérico de una columna, o el valor por defecto si no es un número."""
    v = fila.get(clave, '')
    try:
        return float(v)
    except (TypeError, ValueError):
        return defecto


def motivo(fila):
    """Motivo de fin de un episodio ("completado" si llegó al límite de tiempo)."""
    m = (fila.get('motivo_fin') or '').strip()
    if not m and num(fila, 'completado_sin_intervencion', 0) >= 1:
        return 'completado'
    return m


def episodios_validos(carpeta):
    """Episodios de un registro, sin los cortados a mano (Ctrl+C, cambio de modo)."""
    filas = leer_csv(Path(carpeta) / 'episodios.csv')
    return [f for f in filas if motivo(f) not in IGNORAR_MOTIVOS and num(f, 'pasos', 0) > 0]


def ruta(p):
    """Ruta relativa a p3_followcity, o la absoluta tal cual."""
    p = Path(p)
    return p if p.is_absolute() else CARPETA / p


# ----------------------------------------------------------------------
# Estilo común
# ----------------------------------------------------------------------
def estilo():
    """Estilo común de las figuras."""
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'axes.edgecolor': REJILLA, 'axes.labelcolor': TEXTO_2, 'axes.titlecolor': TEXTO,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'xtick.color': TEXTO_2, 'ytick.color': TEXTO_2,
        'axes.grid': True, 'grid.color': REJILLA, 'grid.linewidth': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.fontsize': 8,
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.dpi': 110,
    })


def guardar(fig, salida, nombre):
    """Guarda la figura en PNG y PDF."""
    for ext in ('png', 'pdf'):
        fig.savefig(salida / '{}.{}'.format(nombre, ext))
    plt.close(fig)
    print('  ', salida / (nombre + '.png'))


def media_movil(x, ventana):
    """Media móvil de los últimos "ventana" valores, ignorando NaN."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.nanmean(x[max(0, i - ventana + 1):i + 1])
    return out


# ----------------------------------------------------------------------
# Figura 1: curvas de aprendizaje
# ----------------------------------------------------------------------
def cargar_entrenamientos(cfg):
    """Carga los episodios de cada entrenamiento listado en la configuración."""
    datos = []
    for i, exp in enumerate(cfg['entrenamientos']):
        eps, cortes = [], []
        for tramo in exp['tramos']:
            if eps:
                cortes.append((len(eps), tramo.get('nota', '')))
            eps += episodios_validos(ruta(tramo['carpeta']))
        datos.append(dict(nombre=exp['nombre'], color=SERIE[exp.get('color', i)],
                          duracion_max=exp['duracion_max_s'], eps=eps, cortes=cortes))
    return datos


def fig_curvas(datos, salida, ventana):
    """Figura de curvas de aprendizaje: duración y completados en media móvil."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    for d in datos:
        x = np.arange(1, len(d['eps']) + 1)
        dur = [num(e, 'duracion_s') for e in d['eps']]
        comp = [100.0 * (motivo(e) == 'completado') for e in d['eps']]
        for ax, y in ((ax1, media_movil(dur, ventana)), (ax2, media_movil(comp, ventana))):
            ax.plot(x, y, color=d['color'], lw=2, label=d['nombre'], solid_capstyle='round')
            ax.annotate(d['nombre'], (x[-1], y[-1]), xytext=(4, 0), textcoords='offset points',
                        va='center', fontsize=8, color=TEXTO)
        for pos, nota in d['cortes']:
            for ax in (ax1, ax2):
                ax.axvline(pos + 0.5, color=REFERENCIA, lw=1, ls=':')
            ax1.annotate(nota, (pos + 0.5, ax1.get_ylim()[1]), xytext=(3, -2),
                         textcoords='offset points', fontsize=7, color=TEXTO_2, va='top')
    maximos = sorted({d['duracion_max'] for d in datos})
    for m in maximos:
        quien = ', '.join(d['nombre'] for d in datos if d['duracion_max'] == m)
        ax1.axhline(m, color=REFERENCIA, lw=1, ls='--')
        ax1.annotate('máximo {} ({:.0f} s)'.format(quien, m), (0, m), xytext=(2, 3),
                     xycoords=('axes fraction', 'data'), textcoords='offset points',
                     fontsize=7, color=TEXTO_2)
    ax1.set_ylim(0, max(maximos) * 1.12)
    ax1.set_ylabel('Duración del episodio (s)')
    ax1.set_title('(a) Duración de los episodios de entrenamiento · media móvil de {}'.format(ventana))
    ax2.set_ylim(-3, 108)
    ax2.set_ylabel('Episodios completados (%)')
    ax2.set_xlabel('Episodio de entrenamiento')
    ax2.set_title('(b) Episodios completados sin intervención · media móvil de {}'.format(ventana))
    ax2.legend(loc='upper left', ncol=len(datos))
    # Repintar las notas de los cortes con los límites definitivos
    for t in list(ax1.texts):
        if t.get_text() in {n for d in datos for _, n in d['cortes']}:
            t.xy = (t.xy[0], ax1.get_ylim()[1])
    ax1.set_xlim(0, max(len(d['eps']) for d in datos) * 1.08)
    fig.tight_layout()
    guardar(fig, salida, 'fig1_curvas_aprendizaje')


# ----------------------------------------------------------------------
# Figura 2: motivos de fin por bloques
# ----------------------------------------------------------------------
def fig_motivos(datos, salida, bloque):
    """Figura de motivos de fin por bloques de episodios."""
    fig, axes = plt.subplots(1, len(datos), figsize=(7.0, 2.9), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], datos):
        n = len(d['eps'])
        bloques = [(i, min(i + bloque, n)) for i in range(0, n, bloque)]
        etiquetas = ['{}–{}'.format(a + 1, b) for a, b in bloques]
        base = np.zeros(len(bloques))
        for k, (clave, texto) in enumerate(MOTIVOS):
            frac = np.array([100.0 * sum(motivo(e) == clave for e in d['eps'][a:b]) / (b - a)
                             for a, b in bloques])
            ax.bar(range(len(bloques)), frac, bottom=base, color=SERIE[k], width=0.78,
                   edgecolor='white', linewidth=1.0, label=texto)
            base += frac
        otros = 100.0 - base
        if np.any(otros > 0.5):
            ax.bar(range(len(bloques)), otros, bottom=base, color=REFERENCIA, width=0.78,
                   edgecolor='white', linewidth=1.0, label='Otros')
        ax.set_xticks(range(len(bloques)))
        ax.set_xticklabels(etiquetas, rotation=45, ha='right', fontsize=7)
        ax.set_title(d['nombre'])
        ax.grid(axis='x', visible=False)
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel('Episodios (%)')
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(l), bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
    fig.supxlabel('Bloque de episodios de entrenamiento', fontsize=9, color=TEXTO_2)
    fig.tight_layout()
    guardar(fig, salida, 'fig2_motivos_fin')


# ----------------------------------------------------------------------
# Evaluaciones: métricas, tabla y figura 3
# ----------------------------------------------------------------------
def metricas_evaluacion(carpeta):
    """Métricas medias de una carpeta de evaluación."""
    eps = episodios_validos(carpeta)
    n = len(eps)
    paradas = sum(num(e, 'paradas_guia', 0) for e in eps)
    sup = sum(num(e, 'paradas_superadas', 0) for e in eps)
    media = lambda k: float(np.nanmean([num(e, k) for e in eps])) if eps else float('nan')  # noqa: E731
    return dict(
        n=n,
        completados=sum(motivo(e) == 'completado' for e in eps),
        completados_pct=100.0 * sum(motivo(e) == 'completado' for e in eps) / n if n else float('nan'),
        contactos=int(sum(num(e, 'contactos', 0) for e in eps)),
        paradas=int(paradas), paradas_superadas=int(sup),
        paradas_pct=100.0 * sup / paradas if paradas else float('nan'),
        fuera_carril_pct=media('salidas_carril_pct_pasos'),
        salidas_carril=int(sum(num(e, 'salidas_carril_eventos', 0) for e in eps)),
        en_banda_pct=media('separacion_en_banda_pct_pasos'),
        separacion_m=media('separacion_media_m'),
        desviacion_deg=media('desviacion_media_abs_deg'),
        duracion_s=media('duracion_s'),
        motivos={m: sum(motivo(e) == m for e in eps) for m in {motivo(e) for e in eps}},
    )


def fmt(x, dec=1):
    """Número con coma decimal, o "—" si falta."""
    return '—' if x is None or (isinstance(x, float) and math.isnan(x)) else \
        ('{:.%df}' % dec).format(x).replace('.', ',')


def tabla_evaluacion(evals, salida):
    """Escribe la tabla de resultados de las evaluaciones (Markdown y CSV)."""
    cab = ['Controlador', 'Recorridos', 'Completados', 'Contactos', 'Paradas superadas',
           'Pasos fuera de carril (%)', 'Salidas de carril', 'Separación en banda (%)',
           'Separación media (m)', 'Desviación media (°)', 'Duración media (s)']
    filas = []
    for ev in evals:
        m = ev['m']
        filas.append([ev['nombre'], str(m['n']), '{}/{}'.format(m['completados'], m['n']),
                      str(m['contactos']), '{}/{}'.format(m['paradas_superadas'], m['paradas']),
                      fmt(m['fuera_carril_pct']), str(m['salidas_carril']), fmt(m['en_banda_pct']),
                      fmt(m['separacion_m'], 3), fmt(m['desviacion_deg']), fmt(m['duracion_s'])])
    with open(salida / 'tabla_resultados.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    with open(salida / 'tabla_resultados.md', 'w', encoding='utf-8') as f:
        f.write('| ' + ' | '.join(cab) + ' |\n|' + '---|' * len(cab) + '\n')
        for fila in filas:
            f.write('| ' + ' | '.join(fila) + ' |\n')
        f.write('\nNotas:\n')
        for ev in evals:
            if ev.get('nota'):
                f.write('- {}: {}\n'.format(ev['nombre'], ev['nota']))
    print('  ', salida / 'tabla_resultados.md')


def fig_evaluacion(evals, salida):
    """Figura de barras con las métricas de cada evaluación."""
    paneles = [
        ('completados_pct', '(a) Recorridos completados (%)', 100),
        ('paradas_pct', '(b) Paradas del guía superadas (%)', 100),
        ('en_banda_pct', '(c) Pasos con separación en banda (%)', 100),
        ('fuera_carril_pct', '(d) Pasos fuera de carril (%) · menos es mejor', None),
    ]
    nombres = ['{}  (n={})'.format(ev['nombre'], ev['m']['n']) for ev in evals]
    colores = [REFERENCIA if ev.get('referencia') else SERIE[ev.get('color', 0)] for ev in evals]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 0.62 * len(evals) + 1.6), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(evals))[::-1]
    for ax, (clave, titulo, tope) in zip(axes, paneles):
        vals = np.array([ev['m'][clave] for ev in evals], float)
        ax.barh(y, np.nan_to_num(vals), color=colores, height=0.62, edgecolor='white', linewidth=1)
        top = tope or max(5.0, np.nanmax(vals) * 1.25 if np.any(~np.isnan(vals)) else 5.0)
        ax.set_xlim(0, top * 1.18)
        for yi, v in zip(y, vals):
            ax.annotate(fmt(v, 0) if not math.isnan(v) else '—', (0 if math.isnan(v) else v, yi),
                        xytext=(3, 0), textcoords='offset points', va='center', fontsize=7.5,
                        color=TEXTO)
        ax.set_title(titulo, fontsize=8.5)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='x', labelsize=7)
    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(nombres, fontsize=8)
    fig.tight_layout()
    guardar(fig, salida, 'fig3_evaluacion')


# ----------------------------------------------------------------------
# Figura 4: un recorrido de evaluación
# ----------------------------------------------------------------------
def fig_recorrido(cfg_rec, salida, metricas_cfg):
    """Figura de un recorrido de evaluación: separación y velocidades."""
    filas = leer_csv(ruta(cfg_rec['carpeta']) / 'pasos.csv')
    filas = [f for f in filas if int(num(f, 'episodio', -1)) == int(cfg_rec['episodio'])]
    if not filas:
        print('   (sin pasos del episodio {}: se omite la figura 4)'.format(cfg_rec['episodio']))
        return
    t0 = num(filas[0], 't_s')
    t = np.array([num(f, 't_s') - t0 for f in filas])
    sep = np.array([num(f, 'priv_distancia_m') for f in filas])
    vg = np.array([num(f, 'priv_guia_velocidad_m_s') for f in filas])
    vs = np.array([num(f, 'cmd_v_m_s') for f in filas])
    parado = np.array([num(f, 'priv_guia_parado', 0) >= 0.5 for f in filas])
    banda = metricas_cfg.get('banda_m', [0.20, 0.45])
    objetivo = metricas_cfg.get('separacion_objetivo_m', 0.32)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    # Paradas del guía: franjas grises en ambos paneles
    inicio = None
    for i, p in enumerate(np.append(parado, False)):
        if p and inicio is None:
            inicio = i
        elif not p and inicio is not None:
            for ax in (ax1, ax2):
                ax.axvspan(t[inicio], t[min(i, len(t) - 1)], color='#f0f0f0', lw=0, zorder=0)
            inicio = None
    ax1.axhspan(banda[0], banda[1], color=SERIE[0], alpha=0.08, lw=0, zorder=0)
    ax1.annotate('banda objetivo {}–{} m · objetivo {} m (discontinua)'.format(
                 fmt(banda[0], 2), fmt(banda[1], 2), fmt(objetivo, 2)),
                 (0.99, 0.97), xycoords='axes fraction', ha='right', va='top',
                 fontsize=7, color=TEXTO_2)
    ax1.axhline(objetivo, color=REFERENCIA, lw=1, ls='--')
    ax1.plot(t, sep, color=SERIE[0], lw=2)
    ax1.set_ylabel('Separación (m)')
    ax1.set_ylim(0, max(0.85, np.nanmax(sep) * 1.15))
    ax1.set_title('(a) Separación al guía · franjas grises: guía parado')
    ax2.plot(t, vg, color=SERIE[1], lw=2, label='Guía (verdad del simulador)')
    ax2.plot(t, vs, color=SERIE[0], lw=1.2, label='Seguidor (consigna de la política)')
    ax2.set_ylabel('Velocidad (m/s)')
    ax2.set_xlabel('Tiempo (s)')
    ax2.set_title('(b) Velocidad lineal')
    ax2.legend(loc='upper left', ncol=2)
    ax2.set_ylim(0, max(0.42, np.nanmax(np.concatenate([vg, vs])) * 1.35))
    fig.suptitle(cfg_rec.get('titulo', ''), x=0.01, ha='left', fontsize=10, color=TEXTO)
    fig.tight_layout()
    guardar(fig, salida, 'fig4_recorrido_ejemplo')


# ----------------------------------------------------------------------
def tabla_entrenamiento(datos, salida):
    """Escribe la tabla de episodios, pasos y horas de cada entrenamiento."""
    with open(salida / 'tabla_entrenamiento.md', 'w', encoding='utf-8') as f:
        f.write('| Versión | Episodios | Pasos | Horas de simulación | Completados (últimos 50) |\n'
                '|---|---|---|---|---|\n')
        for d in datos:
            eps = d['eps']
            pasos = int(sum(num(e, 'pasos', 0) for e in eps))
            horas = sum(num(e, 'duracion_s', 0) for e in eps) / 3600.0
            ult = eps[-50:]
            comp = sum(motivo(e) == 'completado' for e in ult)
            f.write('| {} | {} | {} | {} | {}/{} |\n'.format(d['nombre'], len(eps), pasos,
                                                             fmt(horas, 1), comp, len(ult)))
    print('  ', salida / 'tabla_entrenamiento.md')


def main():
    """Genera las figuras y tablas listadas en figuras_config.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(CARPETA / 'herramientas' / 'figuras_config.json'))
    p.add_argument('--salida', default='figuras')
    p.add_argument('--ventana', type=int, default=20, help='media móvil (episodios)')
    p.add_argument('--bloque', type=int, default=50, help='episodios por bloque en la figura 2')
    args = p.parse_args()
    cfg = json.load(open(args.config, encoding='utf-8'))
    salida = ruta(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    estilo()
    print('Figuras en', salida)

    datos = cargar_entrenamientos(cfg)
    fig_curvas(datos, salida, args.ventana)
    fig_motivos(datos, salida, args.bloque)
    tabla_entrenamiento(datos, salida)

    evals = []
    for i, ev in enumerate(cfg['evaluaciones']):
        carpeta = ruta(ev['carpeta'])
        if not (carpeta / 'episodios.csv').exists():
            print('   (no existe {}: se omite)'.format(carpeta))
            continue
        evals.append(dict(ev, m=metricas_evaluacion(carpeta)))
    if evals:
        tabla_evaluacion(evals, salida)
        fig_evaluacion(evals, salida)
    if cfg.get('recorrido_ejemplo'):
        fig_recorrido(cfg['recorrido_ejemplo'], salida, cfg.get('metricas', {}))


if __name__ == '__main__':
    main()
