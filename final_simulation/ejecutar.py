"""
ejecutar.py — Simulación completa del paper (Tabla III y resultados del enlace).

Uso, desde esta carpeta:
    python ejecutar.py            # corrida completa
    python ejecutar.py --rapido   # pocos episodios y 1 época, solo para probar que corre

La primera corrida calcula la tabla de sombras (~2 min), entrena f_loc (~1 min)
y los dos CNN-GRU (~8 min cada uno en una CPU de 2 núcleos). Después reutiliza
tabla_sombra.npz, floc.pt y cnn_gru_*.pt; bórralos para recalcular.

Salidas: resultados_final.json y RESULTADOS.md.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import evaluacion_final as ev
import fuentes as fu
import modelo_final as mdl
import ris_vlc as rv
import sim_final as sim
import sombra as so

AQUI = Path(__file__).resolve().parent
CFG = sim.CFG
SEMILLAS = dict(train=1000, val=2000, calibracion=3000, test_normal=4000, test_anomalia=5000,
                sombra=6000, floc=0, cnn_gru=0)
N = dict(train=160, val=40, calibracion=40, test_normal=40, test_anomalia=40)
FUENTES = ['terminal', 'terminal_ir', 'sombra']
NOMBRE_FUENTE = {'terminal': '1: terminal, baseline', 'terminal_ir': '1: terminal + IR',
                 'sombra': '2: device-free'}
EVENTO_EN = {'caida': 'Fall', 'detencion': 'Stop', 'deambulacion': 'Wand.', 'marcha_lenta': 'Slow'}

# Valores publicados en el paper (Tabla III y Sec. III-B), para comparar
PAPER = {
    'terminal': dict(err_1s_cm=8.2, fa_h=1.3, caida=78, detencion=100, deambulacion=70, marcha_lenta=0,
                     retardo_caida_s=4.8),
    'terminal_ir': dict(err_1s_cm=7.5, fa_h=1.3, caida=35, detencion=95, deambulacion=35, marcha_lenta=0,
                        sin_reporte_pct=55.5, suspendido_pct=74.5, tau_sin_suspension_m=1.31),
    'sombra': dict(err_1s_cm=8.8, fa_h=0.7, caida=100, detencion=100, deambulacion=48, marcha_lenta=0,
                   error_localizacion_cm=7.1, retardo_caida_s=0.5),
    'enlace': dict(sin_dispositivo_normal=7.87, ideal_normal=9.99, sin_dispositivo_caida=1.13),
}


def log(*a):
    print(*a, flush=True)


def generar_episodios(n):
    eps = dict(tr=sim.generar(SEMILLAS['train'], n['train']),
               va=sim.generar(SEMILLAS['val'], n['val']),
               cal=sim.generar(SEMILLAS['calibracion'], n['calibracion']),
               norm=sim.generar(SEMILLAS['test_normal'], n['test_normal']))
    eps['anom'] = {a: sim.generar(SEMILLAS['test_anomalia'] + i, n['test_anomalia'], a)
                   for i, a in enumerate(sim.ANOMALIAS)}
    return eps


def aplicar(fn, eps, conjuntos=('tr', 'va', 'cal', 'norm')):
    out = {k: [fn(e) for e in eps[k]] for k in conjuntos}
    out['anom'] = {a: [fn(e) for e in v] for a, v in eps['anom'].items()}
    return out


def preparar_floc(tabla, sensado, rapido):
    ruta = AQUI / 'floc.pt'
    floc = fu.MLPLoc(len(tabla['P0']))
    if ruta.exists() and not rapido:
        floc.load_state_dict(torch.load(ruta)); floc.eval()
        return floc
    floc = fu.entrenar_floc(tabla, sensado, seed=SEMILLAS['floc'], epocas=200 if rapido else 4000, log=log)
    if not rapido:
        torch.save(floc.state_dict(), ruta)
    return floc


def preparar_predictor(fuente, datos, rapido):
    ruta = AQUI / f'cnn_gru_{fuente}.pt'
    modelo = mdl.CNNGRU()
    info = {}
    if ruta.exists() and not rapido:
        modelo.load_state_dict(torch.load(ruta))
        info = json.load(open(AQUI / f'entrenamiento_{fuente}.json'))
    else:
        Xtr, Ytr = mdl.ventanas(datos['tr'], stride=4)
        Xva, Yva = mdl.ventanas(datos['va'], stride=5)
        log(f'Entrenando CNN-GRU ({fuente}): {len(Xtr)} ventanas')
        t0 = time.time()
        hist = mdl.entrenar(modelo, Xtr, Ytr, Xva, Yva, epocas=1 if rapido else 12,
                            seed=SEMILLAS['cnn_gru'], log=log)
        info = dict(hist=hist, segundos=time.time() - t0, n_train=len(Xtr))
        if not rapido:
            torch.save(modelo.state_dict(), ruta)
            json.dump(info, open(AQUI / f'entrenamiento_{fuente}.json', 'w'), indent=1)
    modelo.eval()
    return modelo, info


def evaluar_alerta(datos, modelo, fuente):
    sc = dict(cal=[ev.puntajes(e, modelo) for e in datos['cal']],
              norm=[ev.puntajes(e, modelo) for e in datos['norm']],
              anom={a: [ev.puntajes(e, modelo) for e in v] for a, v in datos['anom'].items()})
    metodos_res = ['cnn_gru', 'cv', 'reactivo'] + (['cnn_gru_sin_suspension'] if fuente == 'terminal_ir' else [])
    tau = {m: ev.umbral_calibrado(sc['cal'], m) for m in metodos_res}
    tau['regla'] = ev.TAU_REGLA
    todos_sc = sc['cal'] + sc['norm'] + sum(sc['anom'].values(), [])
    ev.combinar(todos_sc, tau['cnn_gru'])
    tau['combinado'] = 1.0
    eps_fa = datos['norm'] + sum(datos['anom'].values(), [])
    sc_fa = sc['norm'] + sum(sc['anom'].values(), [])
    res = {}
    for m in ev.METODOS + (['cnn_gru_sin_suspension'] if fuente == 'terminal_ir' else []):
        fila = dict(umbral=tau[m], falsas_por_hora=ev.falsas_por_hora(eps_fa, sc_fa, m, tau[m]))
        for a in sim.ANOMALIAS:
            d, r = ev.deteccion(datos['anom'][a], sc['anom'][a], m, tau[m])
            fila[a] = dict(deteccion=d, retardo_mediano_s=float(np.median(r)) if r else None,
                           retardo_max_s=float(np.max(r)) if r else None)
        res[m] = fila
    extra = dict(err_1s_cm=100 * ev.error_prediccion_1s(datos['norm'], sc['norm']))
    if fuente == 'sombra':
        extra['error_localizacion_cm'] = 100 * float(np.mean(np.concatenate(
            [np.linalg.norm(e['obs'] - e['body'], axis=1) for e in datos['norm']])))
    if fuente == 'terminal_ir':
        ok = np.concatenate([e['ok'] for e in datos['norm']])
        activo = np.concatenate([s['activo'] for s in sc['norm']])
        extra.update(sin_reporte_pct=100 * float((~ok).mean()),
                     suspendido_pct=100 * float((~activo).mean()),
                     tau_sin_suspension_m=tau['cnn_gru_sin_suspension'])
    return res, extra, sc


def evaluar_enlace(D, SC):
    esc = rv.Escenario()
    t0 = CFG['history'] + CFG['horizon']

    def acumular(eps_s, sc_s, eps_t, sc_t, desde_evento):
        acc = {}
        for es, ss, et, st in zip(eps_s, sc_s, eps_t, sc_t):
            r = ev.evaluar_enlace(esc, es, ss, et, st)
            k = es['t_ev'] - t0 if desde_evento else 0
            for c, v in r.items():
                acc.setdefault(c, []).append(v[k:])
        return {c: dict(tasa=float(np.concatenate(v).mean()),
                        indisponibilidad_pct=float(100 * (np.concatenate(v) < CFG['r_min']).mean()))
                for c, v in acc.items()}

    out = {'normal': acumular(D['sombra']['norm'], SC['sombra']['norm'],
                              D['terminal']['norm'], SC['terminal']['norm'], False)}
    for a in sim.ANOMALIAS:
        out[a] = acumular(D['sombra']['anom'][a], SC['sombra']['anom'][a],
                          D['terminal']['anom'][a], SC['terminal']['anom'][a], True)
    return out


def pct(x):
    return f'{100 * x:.0f}%'


def informe(R):
    A, X, E = R['alerta'], R['extra'], R['enlace']
    L = ['# Resultados de la simulación final (reconstrucción)', '',
         'Generado por `ejecutar.py`. Detector: residuo CNN-GRU + regla de inmovilidad.', '',
         '## Tabla III (reconstruida)', '',
         '| Case / source | Err. 1 s | FA/h | Fall | Stop | Wand. | Slow |', '|---|---|---|---|---|---|---|']
    for f in FUENTES:
        c = A[f]['combinado']
        L.append(f"| {NOMBRE_FUENTE[f]} | {X[f]['err_1s_cm']:.1f} cm | {c['falsas_por_hora']:.1f} | "
                 + ' | '.join(pct(c[a]['deteccion']) for a in sim.ANOMALIAS) + ' |')
    L += ['', '## Comparación con el paper', '',
          '| Valor | Paper (primera versión) | Esta simulación |', '|---|---|---|']
    for f in FUENTES:
        c, p = A[f]['combinado'], PAPER[f]
        L.append(f"| {NOMBRE_FUENTE[f]}: Err. 1 s | {p['err_1s_cm']} cm | {X[f]['err_1s_cm']:.1f} cm |")
        L.append(f"| {NOMBRE_FUENTE[f]}: FA/h | {p['fa_h']} | {c['falsas_por_hora']:.1f} |")
        for a in sim.ANOMALIAS:
            L.append(f"| {NOMBRE_FUENTE[f]}: {EVENTO_EN[a]} | {p[a]}% | {pct(c[a]['deteccion'])} |")
    rc = A['terminal']['combinado']['caida']['retardo_mediano_s']
    rs = A['sombra']['combinado']['caida']['retardo_mediano_s']
    rsm = A['sombra']['combinado']['caida']['retardo_max_s']
    L += [f"| Terminal, baseline: retardo de caída (mediana) | 4.8 s | {rc if rc is None else f'{rc:.1f} s'} |",
          f"| Sin dispositivo: retardo de caída (mediana / máximo) | todas ≤ 0.5 s | "
          f"{rs if rs is None else f'{rs:.1f} s'} / {rsm if rsm is None else f'{rsm:.1f} s'} |",
          f"| Sin dispositivo: error de localización | 7.1 cm | {X['sombra']['error_localizacion_cm']:.1f} cm |",
          f"| IR: intervalos sin reporte | 55.5% | {X['terminal_ir']['sin_reporte_pct']:.1f}% |",
          f"| IR: detectores suspendidos | 74.5% | {X['terminal_ir']['suspendido_pct']:.1f}% |",
          f"| IR sin suspensión: umbral τ | 1.31 m | {X['terminal_ir']['tau_sin_suspension_m']:.2f} m |",
          f"| Enlace, normal, sin dispositivo | 7.87 bits/s/Hz | {E['normal']['sin_dispositivo']['tasa']:.2f} bits/s/Hz |",
          f"| Enlace, normal, posición exacta (ideal) | 9.99 bits/s/Hz | {E['normal']['ideal']['tasa']:.2f} bits/s/Hz |",
          f"| Enlace, tras caída, sin dispositivo | 1.13 bits/s/Hz | {E['caida']['sin_dispositivo']['tasa']:.2f} bits/s/Hz |"]
    L += ['', '## Todos los detectores', '',
          '| Fuente | Detector | τ | FA/h | Fall | Stop | Wand. | Slow |', '|---|---|---|---|---|---|---|---|']
    for f in FUENTES:
        for m, c in A[f].items():
            L.append(f"| {NOMBRE_FUENTE[f]} | {ev.NOMBRE_METODO[m]} | {c['umbral']:.2f} | {c['falsas_por_hora']:.1f} | "
                     + ' | '.join(pct(c[a]['deteccion']) for a in sim.ANOMALIAS) + ' |')
    L += ['', '## Enlace de datos (tasa media / indisponibilidad con R_min = 5 bits/s/Hz)', '',
          '| Escenario | ' + ' | '.join(E['normal']) + ' |', '|---|' + '---|' * len(E['normal'])]
    for k, v in E.items():
        L.append(f"| {sim.ETIQUETAS[k]} | " + ' | '.join(
            f"{v[c]['tasa']:.2f} / {v[c]['indisponibilidad_pct']:.0f}%" for c in E['normal']) + ' |')
    L += ['', 'Normal: episodio completo. Eventos: desde el evento hasta el final del episodio.', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rapido', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2)
    t_ini = time.time()
    n = {k: (min(v, 4) if args.rapido else v) for k, v in N.items()}
    if args.rapido:
        n['train'] = 6

    log('1) Sensado por sombra')
    tabla = so.tabla_delta_p(AQUI / 'tabla_sombra.npz')
    sensado = so.Sensado()
    floc = preparar_floc(tabla, sensado, args.rapido)

    log('2) Episodios y fuentes de posición')
    eps = generar_episodios(n)
    rng_s = np.random.default_rng(SEMILLAS['sombra'])
    D = dict(terminal=aplicar(fu.terminal_exacto, eps),
             terminal_ir=aplicar(fu.terminal_ir, eps, conjuntos=('cal', 'norm')),
             sombra=aplicar(lambda e: fu.sin_dispositivo(e, sensado, tabla, floc, rng_s), eps))

    log('3) Predictores')
    modelos, entrenamiento = {}, {}
    for f in ['terminal', 'sombra']:
        modelos[f], entrenamiento[f] = preparar_predictor(f, D[f], args.rapido)
    modelos['terminal_ir'] = modelos['terminal']     # entrenado con reportes frescos

    log('4) Alerta')
    alerta, extra, SC = {}, {}, {}
    for f in FUENTES:
        alerta[f], extra[f], SC[f] = evaluar_alerta(D[f], modelos[f], f)
        c = alerta[f]['combinado']
        log(f"  {NOMBRE_FUENTE[f]}: Err1s {extra[f]['err_1s_cm']:.1f} cm, FA/h {c['falsas_por_hora']:.1f}, "
            + ', '.join(f"{EVENTO_EN[a]} {pct(c[a]['deteccion'])}" for a in sim.ANOMALIAS))

    log('5) Enlace de datos')
    enlace = evaluar_enlace(D, SC)

    R = dict(parametros_modelo=int(sum(p.numel() for p in modelos['sombra'].parameters())),
             episodios=n, alerta=alerta, extra=extra, enlace=enlace,
             entrenamiento={f: dict(segundos=v.get('segundos'), n_train=v.get('n_train'),
                                    error_val_final_cm=100 * v['hist'][-1][1] if v.get('hist') else None)
                            for f, v in entrenamiento.items()},
             paper=PAPER, segundos=time.time() - t_ini)
    sufijo = '_rapido' if args.rapido else ''
    json.dump(R, open(AQUI / f'resultados_final{sufijo}.json', 'w'), indent=1, ensure_ascii=False)
    (AQUI / f'RESULTADOS{sufijo}.md').write_text(informe(R))
    log(informe(R))
    log(f'Listo en {time.time() - t_ini:.0f} s')


if __name__ == '__main__':
    main()
