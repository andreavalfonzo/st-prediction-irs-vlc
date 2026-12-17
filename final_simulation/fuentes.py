"""
fuentes.py — Las tres fuentes de la posición p~_t de la ec. (6) del paper.

  Caso 1, terminal (baseline):  la posición exacta del terminal.
  Caso 1, terminal + IR:        los reportes que el terminal envía por el enlace
                                IR de subida; si un reporte no llega, el
                                controlador conserva el último.
  Caso 2, sin dispositivo:      f_loc(P_0 - P_t), la posición estimada a partir
                                de la sombra del cuerpo (sombra.py).

Cada fuente devuelve un episodio con:
  obs    posición que recibe el controlador (T, 2)
  target posición verdadera de lo que esa fuente sigue (T, 2): el terminal en
         el caso 1 y el cuerpo en el caso 2. Es la referencia del error de
         predicción y la salida que aprende el predictor.
  ok     (solo IR) True si en ese intervalo llegó un reporte.
"""
from statistics import NormalDist

import numpy as np
import torch
import torch.nn as nn

import ris_vlc as rv
import sombra as so
from sim_final import CFG

K_B = 1.380649e-23

# ---------------------------------------------------------------------
# Enlace IR de subida (de wearable-comparison/wearable_comparison.py)
# ---------------------------------------------------------------------
IR = dict(
    led_power_w=0.44,              # [14] LED IR, 440 mW
    led_semiangle_deg=60.0,        # [14]
    rx_fov_deg=50.0,               # [14]
    rx_refractive_index=1.5,       # [14]
    rx_area_m2=7.1e-6,             # [14] 7.1 mm^2
    rx_position=(2.5, 2.5, 3.0),   # receptor junto a la luminaria, mirando hacia abajo
    apd_gain=10.0,                 # [14]
    responsivity_a_w=0.4,          # [15]
    temperature_k=290.0,           # [14]
    load_resistor_ohm=50.0,        # [14]
    bandwidth_hz=100e6,            # [14]
    target_ber=3.8e-3,             # [14]
)
IR['noise_var_a2'] = 4 * K_B * IR['temperature_k'] / IR['load_resistor_ohm'] * IR['bandwidth_hz']
# OOK: BER = Q(sqrt(SNR)) [16]; el reporte llega si la BER no supera la objetivo
IR['snr_min_db'] = float(10 * np.log10(NormalDist().inv_cdf(1 - IR['target_ber']) ** 2))


def _escenario_ir(ir=IR):
    # La ganancia del APD multiplica la fotocorriente: entra como R * G
    return rv.Escenario(semiangulo_deg=ir['led_semiangle_deg'], potencia=ir['led_power_w'],
                        fov_deg=ir['rx_fov_deg'], n_refr=ir['rx_refractive_index'],
                        area_pd=ir['rx_area_m2'], t_filtro=1.0,
                        responsividad=ir['responsivity_a_w'] * ir['apd_gain'],
                        ruido_var=ir['noise_var_a2'])


def snr_subida(e, ir=IR, cfg=CFG):
    """SNR [dB] en el receptor IR en cada intervalo (-inf si está bloqueado o fuera del FOV)."""
    sc = _escenario_ir(ir)
    rx = np.array(ir['rx_position'], float)
    abajo = np.array([0.0, 0.0, -1.0])
    out = np.full(len(e['dev']), -np.inf)
    for t in range(len(e['dev'])):
        if rv.bloquea_los(e['dev'][t], rx, [*e['body'][t], 0.0],
                          radio=cfg['body_radius'], altura=e['body_h'][t]):
            continue
        sc.led_pos = e['dev'][t]
        sc.led_normal = e['dev_normal'][t]
        h = float(rv.ganancia_los(sc, rx, abajo))
        if h > 0:
            out[t] = 10 * np.log10(rv.snr(sc, h))
    return out


# ---------------------------------------------------------------------
# Caso 1: terminal
# ---------------------------------------------------------------------

def terminal_exacto(e):
    """Posición (x, y) exacta del terminal en cada intervalo."""
    o = dict(e)
    o.update(obs=e['dev'][:, :2].copy(), target=e['dev'][:, :2].copy(), fuente='terminal')
    return o


def terminal_ir(e, ir=IR):
    """Reportes de posición del terminal recibidos por el enlace IR."""
    snr_db = snr_subida(e, ir)
    ok = snr_db >= ir['snr_min_db']
    real = e['dev'][:, :2]
    rep = np.empty_like(real)
    ultimo = real[0]                      # emparejamiento inicial
    for t in range(len(real)):
        if ok[t]:
            ultimo = real[t]
        rep[t] = ultimo
    o = dict(e)
    o.update(obs=rep, target=real.copy(), ok=ok, snr_db=snr_db, fuente='terminal_ir')
    return o


def frescos(ok, ventana):
    """True en t si los `ventana` intervalos hasta t (inclusive) trajeron reporte."""
    ok = np.asarray(ok, bool)
    c = np.concatenate([[0], np.cumsum(~ok)])
    t = np.arange(len(ok))
    ini = np.maximum(t - ventana + 1, 0)
    return (c[t + 1] - c[ini] == 0) & (t >= ventana - 1)


# ---------------------------------------------------------------------
# Caso 2: sin dispositivo (sombra)
# ---------------------------------------------------------------------

class MLPLoc(nn.Module):
    """f_loc: Delta P relativo (M) -> (x, y). Capas de 256, 128 y 64 unidades."""

    def __init__(self, m=9):
        super().__init__()
        self.red = nn.Sequential(nn.Linear(m, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
        self.register_buffer('mu', torch.zeros(m))
        self.register_buffer('sd', torch.ones(m))

    def forward(self, x):
        return self.red((x - self.mu) / self.sd) + 2.5


def huellas(tabla, cfg=so.SENSADO):
    """Tabla de huellas 49 x 49 (paso 0.1 m) con el cuerpo de pie."""
    xs = np.round(cfg['huellas_paso'] * np.arange(1, cfg['huellas_n'] + 1), 6)
    ix = np.searchsorted(np.round(tabla['xs'], 6), xs)
    iy = np.searchsorted(np.round(tabla['ys'], 6), xs)
    dP = tabla['dP'][0][np.ix_(ix, iy)]                    # (49, 49, M)
    gx, gy = np.meshgrid(xs, xs, indexing='ij')
    pos = np.column_stack([gx.ravel(), gy.ravel()])
    return so.caracteristicas(dP.reshape(-1, dP.shape[-1]), tabla['P0']), pos


def entrenar_floc(tabla, sensado, seed=0, epocas=4000, log=print):
    """Entrena f_loc con las huellas y lo valida en posiciones fuera de la grilla."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, Y = huellas(tabla)
    modelo = MLPLoc(X.shape[1])
    modelo.mu.copy_(torch.tensor(X.mean(0), dtype=torch.float32))
    modelo.sd.copy_(torch.tensor(X.std(0) + 1e-9, dtype=torch.float32))
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    # Validación: posiciones al azar entre los puntos de la grilla, con ruido de medición
    pv = rng.uniform(0.3, 4.7, (2000, 2))
    dpv = so.interpolar(tabla, pv, 0)
    sig = sensado.sigma_ruido(tabla['P0'][None] - dpv) / so.SENSADO['responsividad']
    Xv = torch.tensor(so.caracteristicas(dpv + rng.normal(0, 1, dpv.shape) * sig, tabla['P0']),
                      dtype=torch.float32)
    opt = torch.optim.Adam(modelo.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas)
    for ep in range(epocas):
        modelo.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.mse_loss(modelo(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 1000 == 0:
            modelo.eval()
            with torch.no_grad():
                err = np.linalg.norm(modelo(Xv).numpy() - pv, axis=1)
            log(f'f_loc época {ep + 1}: error medio fuera de grilla {100 * err.mean():.1f} cm')
    modelo.eval()
    return modelo


@torch.no_grad()
def localizar(floc, dP, P0):
    x = torch.tensor(so.caracteristicas(dP, P0), dtype=torch.float32)
    return floc(x).numpy().astype(float)


def sin_dispositivo(e, sensado, tabla, floc, rng):
    """Posición estimada a partir de la sombra en los fotodiodos del techo."""
    dP = so.lecturas(sensado, tabla, e['body'], e['body_h'], rng)
    o = dict(e)
    o.update(obs=localizar(floc, dP, tabla['P0']), target=e['body'].copy(), fuente='sombra')
    return o
