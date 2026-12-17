"""
evaluacion_final.py — Alerta al cuidador y enlace de datos.

Protocolo (Sec. III-A del paper):
  * Umbral tau de cada residuo: el máximo puntaje en una hora de historial
    normal (40 episodios de calibración). La regla de inmovilidad usa 3 s.
  * Detector combinado: alerta si s_t >= tau o si la cuenta de inmovilidad
    llega a 3 s.
  * Un evento se detecta si hay alerta dentro de los 10 s siguientes.
  * Falsas alarmas por hora: alertas antes de cualquier evento (episodios
    normales y tramo previo al evento), con período refractario de 30 s.
  * Terminal + IR: los detectores se suspenden hasta que reportes frescos
    cubran toda su ventana (L + F + W = 3 s).
"""
import numpy as np

import fuentes as fu
import modelo_final as mdl
import ris_vlc as rv
from sim_final import CFG

METODOS = ['cnn_gru', 'cv', 'reactivo', 'regla', 'combinado']
NOMBRE_METODO = {'cnn_gru': 'CNN-GRU residual', 'cv': 'Constant-velocity residual',
                 'reactivo': 'Reactive residual', 'regla': 'Immobility rule',
                 'combinado': 'CNN-GRU residual + immobility rule',
                 'cnn_gru_sin_suspension': 'CNN-GRU residual, never suspended'}
TAU_REGLA = 3.0
VENTANA_DETECTORES = CFG['history'] + CFG['horizon'] + CFG['score_window']   # 30 muestras


def puntajes(e, modelo, cfg=CFG):
    """Predicciones y puntajes de todos los detectores para un episodio."""
    pm = mdl.predicciones_modelo(modelo, e, cfg)
    pc = mdl.predicciones_cv(e, cfg)
    pr = mdl.predicciones_reactivo(e, cfg)
    s = dict(pm=pm,
             cnn_gru=mdl.suavizar(mdl.residuo(pm, e['obs'], cfg)),
             cv=mdl.suavizar(mdl.residuo(pc, e['obs'], cfg)),
             reactivo=mdl.suavizar(mdl.residuo(pr, e['obs'], cfg)))
    if 'ok' in e:
        # Terminal + IR: sin reportes frescos en toda la ventana, no hay detección
        activo = fu.frescos(e['ok'], VENTANA_DETECTORES)
        s['cnn_gru_sin_suspension'] = s['cnn_gru'].copy()
        s['regla'] = mdl.puntaje_inmovilidad(e, cfg, valido=fu.frescos(e['ok'], 15))
        for k in ['cnn_gru', 'cv', 'reactivo', 'regla']:
            s[k] = np.where(activo, s[k], np.nan)
        s['activo'] = activo
    else:
        s['regla'] = mdl.puntaje_inmovilidad(e, cfg)
    return s


def umbral_calibrado(sc_cal, metodo):
    """Máximo puntaje observado en el historial normal del ocupante."""
    return float(max(np.nanmax(s[metodo]) for s in sc_cal))


def combinar(scs, tau_cnn):
    """Puntaje del detector combinado, normalizado: alerta cuando llega a 1."""
    for s in scs:
        s['combinado'] = np.fmax(np.nan_to_num(s['cnn_gru'], nan=0.0) / tau_cnn,
                                 np.nan_to_num(s['regla'], nan=0.0) / TAU_REGLA)


def alarmas(score, tau, refractario):
    """Índices donde el puntaje cruza el umbral, con período refractario."""
    idx, ultimo = [], -np.inf
    arriba = np.nan_to_num(score, nan=-np.inf) >= tau
    for t in np.flatnonzero(arriba & ~np.r_[False, arriba[:-1]]):
        if t - ultimo >= refractario:
            idx.append(t); ultimo = t
    return idx


def falsas_por_hora(eps, sc, metodo, tau, cfg=CFG, refractario_s=30.0):
    """Alarmas en episodios normales y en el tramo previo al evento de los anómalos."""
    n, horas = 0, 0.0
    for e, s in zip(eps, sc):
        fin = e['t_ev'] if e['t_ev'] is not None else len(e['obs'])
        n += len(alarmas(s[metodo][:fin], tau, int(refractario_s / cfg['dt'])))
        horas += fin * cfg['dt'] / 3600
    return n / horas


def deteccion(eps, sc, metodo, tau, cfg=CFG, ventana_s=10.0):
    """Fracción de eventos detectados dentro de la ventana y retardos [s]."""
    w = int(ventana_s / cfg['dt'])
    det, ret = 0, []
    for e, s in zip(eps, sc):
        seg = np.nan_to_num(s[metodo][e['t_ev']:e['t_ev'] + w], nan=-np.inf)
        k = np.flatnonzero(seg >= tau)
        if len(k):
            det += 1; ret.append(k[0] * cfg['dt'])
    return det / len(eps), ret


def error_prediccion_1s(eps, scs, cfg=CFG):
    """Error medio [m] de la predicción a 1 s respecto de la posición verdadera de la fuente.
    En terminal + IR solo cuentan las predicciones hechas con una ventana de reportes frescos."""
    F, L = cfg['horizon'], cfg['history']
    errs = []
    for e, s in zip(eps, scs):
        err = np.linalg.norm(s['pm'][:-F, -1] - e['target'][F:], axis=1)
        if 'ok' in e:
            err = err[fu.frescos(e['ok'], L)[:-F]]
        errs.append(err)
    return float(np.nanmean(np.concatenate(errs)))


# ---------------------------------------------------------------------
# Enlace de datos
# ---------------------------------------------------------------------

def _rumbo(d, previo, minimo=0.15):
    n = np.linalg.norm(d)
    return d / n if n > minimo else previo


def evaluar_enlace(esc, e_sombra, s_sombra, e_term=None, s_term=None, cfg=CFG, desde=None):
    """
    Tasa [bits/s/Hz] por intervalo con los espejos apuntados por cada estrategia.
      ideal:            posición exacta del terminal en t+1, sin límite de actuación
      sin_dispositivo:  D^_{t+1} = [p^_{t+1|t} + d_T u^_{t+1}; h_T] con la sombra (Sec. II-B3 del paper)
      terminal:         D^_{t+1} = [p^_{t+1|t}; h_T] con la posición del terminal
    El canal se evalúa con la posición, orientación y bloqueo verdaderos.
    """
    e = e_sombra
    obs, dev, nrm, body, bh = e['obs'], e['dev'], e['dev_normal'], e['body'], e['body_h']
    pm = s_sombra['pm']
    T, dt = len(obs), cfg['dt']
    paso = np.radians(cfg['slew_deg_s']) * dt
    lim = np.radians(cfg['angle_lim_deg'])
    off, z = cfg['device_offset'], cfg['device_height']
    t0 = desde if desde is not None else cfg['history'] + cfg['horizon']
    ctrls = ['ideal', 'sin_dispositivo'] + (['terminal'] if s_term is not None else [])
    ang = {c: np.array(rv.angulos_optimos(esc, [*obs[t0], z])) for c in ctrls}
    if s_term is not None:
        ang['terminal'] = np.array(rv.angulos_optimos(esc, [*e_term['obs'][t0], z]))
    u = np.array([1.0, 0.0])
    tasas = {c: [] for c in ctrls}
    for t in range(t0, T - 1):
        u = _rumbo(pm[t, 2] - obs[t - 6:t - 3].mean(0), u)
        objetivo = {'ideal': dev[t + 1], 'sin_dispositivo': [*(pm[t, 0] + off * u), z]}
        if s_term is not None:
            objetivo['terminal'] = [*s_term['pm'][t, 0], z]
        bloq = rv.bloquea_los(dev[t + 1], esc.led_pos, [*body[t + 1], 0.0],
                              radio=cfg['body_radius'], altura=bh[t + 1])
        for c in ctrls:
            obj = np.array(rv.angulos_optimos(esc, objetivo[c]))
            if c != 'ideal':
                obj = np.clip(ang[c] + np.clip(obj - ang[c], -paso, paso), -lim, lim)
            ang[c] = obj
            normales = rv.normal_desde_angulos(obj[0], obj[1])
            h = rv.ganancia_total(esc, dev[t + 1], nrm[t + 1], normales, bloq)
            tasas[c].append(rv.tasa(esc, h))
    return {c: np.array(v) for c, v in tasas.items()}
