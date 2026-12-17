"""
sim_final.py — Rutina del ocupante, terminal VLC y eventos anómalos.

Parte de monitoreo_aal/sim_aal.py (rutina, rutas habituales y modelo
cinemático de los eventos) con los cambios de la versión final del paper:

  * Terminal sostenido a 0.3 m delante del cuerpo y a 1.25 m de altura, con
    ángulo de elevación Laplace (media 29.78°, desv. 7.87°) [14].
  * El ocupante gira a lo más 156.75°/s [18]. El terminal acompaña la
    orientación del cuerpo, así que al girar describe un arco a su alrededor.
  * El simulador entrega solo la verdad de terreno (cuerpo, altura del cuerpo,
    pose del terminal). Las observaciones de cada fuente de posición se generan
    en fuentes.py.
"""
import numpy as np

import ris_vlc as rv

CFG = dict(
    dt=0.1,                   # s, intervalo de sensado y decisión
    steps=900,                # 90 s por episodio
    history=10,               # L: 1 s de historial
    horizon=10,               # F: 1 s de predicción
    score_window=10,          # W: 1 s
    grid=20,                  # mapas cenitales de 20 x 20
    body_radius=0.15,
    body_height=1.60,
    fallen_height=0.35,       # altura del cilindro con el ocupante en el piso
    device_offset=0.30,       # d_T: distancia del terminal al cuerpo [14]
    device_height=1.25,       # h_T: altura del terminal de pie [14]
    device_floor_height=0.20, # altura del terminal en el piso tras una caída
    elevation_mean_deg=29.78, # [14]
    elevation_std_deg=7.87,   # [14]
    turn_speed_deg_s=156.75,  # [18]
    slew_deg_s=120.0,
    angle_lim_deg=80.0,
    r_min=5.0,
    t_ev_range=(20.0, 60.0),  # s, ventana donde puede ocurrir el evento
)

# Lugares habituales: posición y duración de la estadía [s]
LUGARES = {
    'cama':   dict(xy=(4.00, 4.00), estadia=(6.0, 14.0)),
    'bano':   dict(xy=(0.80, 4.30), estadia=(4.0, 9.0)),
    'sillon': dict(xy=(0.90, 1.20), estadia=(6.0, 14.0)),
    'mesa':   dict(xy=(2.00, 2.80), estadia=(5.0, 12.0)),
    'cocina': dict(xy=(3.90, 0.90), estadia=(4.0, 10.0)),
}
NOMBRES = list(LUGARES)
POI = np.array([LUGARES[n]['xy'] for n in NOMBRES])

# Rutina: probabilidad de ir de un lugar a otro
TRANSICION = {
    'cama':   {'bano': 0.6, 'cocina': 0.2, 'sillon': 0.2},
    'bano':   {'cama': 0.4, 'sillon': 0.3, 'mesa': 0.3},
    'sillon': {'cocina': 0.35, 'mesa': 0.35, 'bano': 0.3},
    'mesa':   {'cocina': 0.4, 'sillon': 0.4, 'bano': 0.2},
    'cocina': {'mesa': 0.6, 'sillon': 0.3, 'cama': 0.1},
}

ANOMALIAS = ['caida', 'detencion', 'deambulacion', 'marcha_lenta']
ETIQUETAS = {'normal': 'Normal', 'caida': 'Fall', 'detencion': 'Prolonged stop',
             'deambulacion': 'Wandering', 'marcha_lenta': 'Slow gait'}
LUGARES_EN = {'cama': 'bed', 'bano': 'bathroom', 'sillon': 'armchair', 'mesa': 'table', 'cocina': 'kitchen'}

SALA = np.array([5.0, 5.0])
CENTRO = SALA / 2


def _desvio_ruta(a, b):
    """Desvío lateral habitual de cada ruta: fijo para el par (a, b)."""
    i, j = sorted((NOMBRES.index(a), NOMBRES.index(b)))
    return 0.35 * np.sin(1.7 * i + 2.9 * j + 0.5)


def _ruta(rng, a, b, p0, p1):
    """Curva de Bézier cuadrática que sigue la ruta habitual entre dos lugares."""
    mid = (p0 + p1) / 2
    d = p1 - p0
    perp = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    w = mid + 0.3 * (CENTRO - mid) + _desvio_ruta(a, b) * perp + rng.normal(0, 0.06, 2)
    u = np.linspace(0, 1, 300)[:, None]
    pts = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * w + u ** 2 * p1
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return pts, s


def _sobre_ruta(pts, s, x):
    k = int(np.clip(np.searchsorted(s, x) - 1, 0, len(s) - 2))
    f = (x - s[k]) / (s[k + 1] - s[k] + 1e-12)
    p = pts[k] + f * (pts[k + 1] - pts[k])
    tang = pts[k + 1] - pts[k]
    return p, tang / (np.linalg.norm(tang) + 1e-12)


def _suave(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _girar(actual, objetivo, max_paso):
    """Lleva la orientación hacia el objetivo sin superar la velocidad de giro."""
    d = (objetivo - actual + np.pi) % (2 * np.pi) - np.pi
    return actual + np.clip(d, -max_paso, max_paso)


def generar_episodio(rng, anomalia=None, cfg=CFG):
    """
    Trayectoria verdadera del cuerpo, su orientación y altura, y la pose del
    terminal. Si se pide una anomalía, ocurre una sola vez a mitad de un
    trayecto habitual.
    """
    T, dt = cfg['steps'], cfg['dt']
    giro_max = np.radians(cfg['turn_speed_deg_s']) * dt
    acc, dec = 0.6, 1.0
    v0 = rng.uniform(0.55, 0.75)                  # velocidad habitual del ocupante
    lugar = rng.choice(NOMBRES)
    anchor = POI[NOMBRES.index(lugar)] + rng.normal(0, 0.08, 2)
    modo, timer = 'estadia', rng.uniform(0.5, LUGARES[lugar]['estadia'][1])
    ou = np.zeros(2)
    rumbo = rng.uniform(-np.pi, np.pi)            # dirección de avance
    frente = rumbo                                # hacia dónde mira el cuerpo
    factor = 1.0
    t_trigger = rng.uniform(*cfg['t_ev_range']) if anomalia else np.inf
    t_ev = None

    body = np.empty((T, 2)); head = np.empty(T)
    dev_z = np.full(T, cfg['device_height']); tilt = np.zeros(T); tilt_az = np.zeros(T)
    body_h = np.full(T, cfg['body_height'])
    caido_mask = np.zeros(T, bool)
    caida = None
    z_pie, z_piso = cfg['device_height'], cfg['device_floor_height']

    for t in range(T):
        tiempo = t * dt
        if modo == 'estadia':
            ou = 0.9 * ou + rng.normal(0, 0.006, 2)
            pos = anchor + ou
            timer -= dt
            if timer <= 0:
                opciones = TRANSICION[lugar]
                destino = rng.choice(list(opciones), p=list(opciones.values()))
                p1 = POI[NOMBRES.index(destino)] + rng.normal(0, 0.08, 2)
                pts, s_acum = _ruta(rng, lugar, destino, anchor, p1)
                L, s, v = s_acum[-1], 0.0, 0.0
                vt = v0 * factor * rng.normal(1.0, 0.07)
                modo = 'camino'
        elif modo == 'camino':
            v_obj = min(vt, np.sqrt(2 * acc * max(L - s, 0.0)))
            v = max(v + np.clip(v_obj - v, -dec * dt, acc * dt), 0.05)
            s = min(s + v * dt, L)
            p, tang = _sobre_ruta(pts, s_acum, s)
            rumbo = np.arctan2(tang[1], tang[0])
            lateral = 0.015 * np.sin(2 * np.pi * 1.8 * tiempo) * np.array([-tang[1], tang[0]])
            pos = p + lateral
            if (anomalia and t_ev is None and tiempo >= t_trigger
                    and 0.3 <= s / L <= 0.7):
                t_ev = t
                if anomalia == 'caida':
                    ang = frente + rng.uniform(-0.7, 0.7)
                    caida = dict(p0=pos.copy(), d=rng.uniform(0.5, 0.8),
                                 u=np.array([np.cos(ang), np.sin(ang)]), k=0,
                                 tilt=np.radians(rng.uniform(60, 90)), az=ang)
                    modo, tilt_now, z_now = 'cayendo', 0.0, z_pie
                elif anomalia == 'detencion':
                    modo = 'frenando'
                elif anomalia == 'deambulacion':
                    modo, w, vw = 'deambula', 0.0, rng.uniform(0.3, 0.45)
                elif anomalia == 'marcha_lenta':
                    factor = rng.uniform(0.40, 0.55)
                    vt *= factor
            if modo == 'camino' and s >= L - 1e-6:
                modo, lugar, anchor = 'estadia', destino, pos.copy()
                timer = rng.uniform(*LUGARES[lugar]['estadia'])
                ou = np.zeros(2)
        elif modo == 'cayendo':
            caida['k'] += 1
            f = _suave(caida['k'] / 8)
            pos = np.clip(caida['p0'] + f * caida['d'] * caida['u'], 0.2, SALA - 0.2)
            tilt_now, z_now = f * caida['tilt'], z_pie - f * (z_pie - z_piso)
            if caida['k'] >= 8:
                modo, quieto = 'caido', pos.copy()
        elif modo == 'caido':
            pos = quieto + rng.normal(0, 0.003, 2)
        elif modo == 'frenando':
            v = max(v - dec * dt, 0.0)
            s = min(s + v * dt, L)
            pos, _ = _sobre_ruta(pts, s_acum, s)
            if v == 0.0:
                modo, quieto, ou = 'quieto', pos.copy(), np.zeros(2)
        elif modo == 'quieto':
            ou = 0.9 * ou + rng.normal(0, 0.004, 2)
            pos = quieto + ou
        elif modo == 'deambula':
            w = 0.85 * w + rng.normal(0, 0.9)
            rumbo += w * dt
            vel = vw * np.array([np.cos(rumbo), np.sin(rumbo)])
            nueva = pos + vel * dt
            for ax in range(2):
                if nueva[ax] < 0.4 or nueva[ax] > SALA[ax] - 0.4:
                    vel[ax] *= -1
                    rumbo = np.arctan2(vel[1], vel[0])
            pos = np.clip(pos + vel * dt, 0.3, SALA - 0.3)

        # El cuerpo gira hacia su dirección de avance a lo más a 156.75°/s
        if modo in ('camino', 'deambula'):
            frente = _girar(frente, rumbo, giro_max)

        body[t] = pos
        head[t] = frente
        if modo in ('cayendo', 'caido'):
            caido_mask[t] = True
            if modo == 'cayendo':
                tilt[t], dev_z[t] = tilt_now, z_now
            else:
                tilt[t], dev_z[t] = caida['tilt'], z_piso
            tilt_az[t] = caida['az']
            body_h[t] = cfg['body_height'] - _suave(caida['k'] / 8) * (cfg['body_height'] - cfg['fallen_height'])

    if anomalia and t_ev is None:          # no hubo trayecto apto: se repite
        return generar_episodio(rng, anomalia, cfg)

    # Terminal: delante del cuerpo, en la dirección hacia donde mira
    hd = np.column_stack([np.cos(head), np.sin(head)])
    dev_xy = np.clip(body + cfg['device_offset'] * hd, 0.05, SALA - 0.05)
    dev = np.column_stack([dev_xy, dev_z])
    # Elevación Laplace de [14]; la cara frontal mira al usuario
    b = np.radians(cfg['elevation_std_deg']) / np.sqrt(2)
    alpha = np.clip(rng.laplace(np.radians(cfg['elevation_mean_deg']), b, T), 0.0, np.pi / 2)
    nrm = np.column_stack([-np.sin(alpha)[:, None] * hd, np.cos(alpha)])
    caida_n = np.column_stack([np.sin(tilt) * np.cos(tilt_az),
                               np.sin(tilt) * np.sin(tilt_az), np.cos(tilt)])
    dev_normal = rv.unit(np.where(caido_mask[:, None], caida_n, nrm))

    return dict(body=body, heading=head, body_h=body_h, dev=dev, dev_normal=dev_normal,
                t_ev=t_ev, tipo=anomalia or 'normal')


def generar(seed, n, anomalia=None, cfg=CFG):
    rng = np.random.default_rng(seed)
    return [generar_episodio(rng, anomalia, cfg) for _ in range(n)]
