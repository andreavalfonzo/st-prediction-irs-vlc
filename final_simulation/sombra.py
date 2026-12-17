"""
sombra.py — Sensado de posición sin dispositivo a partir de la sombra del cuerpo.

Modelo físico
-------------
Reflexión difusa (lambertiana) de primer orden, como en el sensado por
variación de potencia reflejada de [13] y la ganancia de reflexión de [16]:

    LED  ->  elemento de superficie (paredes, piso, cabello, camisa)  ->  fotodiodo

    dH_mj = (m+1) A / (2 pi^2 d1^2 d2^2) * rho_j dA_j * cos^m(phi) cos(alpha)
            * cos(beta) * T * g(psi) * cos(psi),         psi <= Psi_c

Los nueve fotodiodos de infraestructura están en el techo (grilla 3x3),
mirando hacia abajo; los ocho exteriores se inclinan 10° hacia la pared más
cercana (los de las esquinas, hacia la esquina). Como están en el mismo plano
que la luminaria y su campo de visión es de 85°, no ven el LED en línea
directa: solo reciben luz reflejada.

El ocupante es un cilindro vertical (radio r, altura h). Cambia la potencia de
cada fotodiodo de tres maneras:
  1. tapa elementos del piso y de las paredes que el LED iluminaría (sombra),
  2. tapa el camino entre algunos elementos y los fotodiodos,
  3. agrega sus propias superficies: la tapa superior (cabello) y el manto
     (camisa), con sus reflectancias.

    P_m(t) = P_tx H_m(t),   Delta P_t = P_0 - P_t = P_tx (H^0 - H_t)    (ec. 3-4)

Como calcular la ganancia con la física completa en cada intervalo es caro, se
precalcula una tabla de Delta P sobre una grilla fina de posiciones (5 cm) para
el cuerpo de pie (1.6 m) y caído (0.35 m), y en la simulación se interpola.
Los cuadros de transición de una caída se calculan con la física completa.

Localización
------------
La tabla de huellas (fingerprints) es la grilla de 49 x 49 posiciones con paso
de 0.1 m (0.1 ... 4.9 m) con el cuerpo de pie. f_loc es una MLP que va de
Delta P (relativo a la línea base de sala vacía) a (x, y).

Unidades SI. Ángulos en radianes salvo donde se indique.
"""
from pathlib import Path

import numpy as np

import ris_vlc as rv

Q_E = 1.602176634e-19
K_B = 1.380649e-23

SENSADO = dict(
    sala=(5.0, 5.0, 3.0),
    led_pos=(2.5, 2.5, 3.0),
    semiangulo_led_deg=60.0,
    potencia_tx=20.0,                 # W ópticos, igual que el enlace de datos
    # Fotodiodos de infraestructura (Tabla II)
    grilla_pd=(5 / 6, 2.5, 25 / 6),   # centros de una grilla 3x3 sobre el techo
    pd_centro=(2.6, 2.5),             # el central, junto a la luminaria
    inclinacion_deg=10.0,             # los ocho exteriores, hacia la pared más cercana
    area_pd=1e-4,                     # 1 cm^2
    fov_deg=85.0,
    n_concentrador=1.5,
    responsividad=1.0,                # A/W
    ancho_banda=5.0,                  # Hz
    temperatura=290.0,                # K (como el receptor IR)
    r_carga=50.0,                     # ohm (como el receptor IR)
    # Reflectancias (Tabla II)
    rho_pared=0.8,
    rho_piso=0.45,
    rho_cabello=0.6,
    rho_camisa=0.3,
    # Discretización
    paso_superficie=0.05,             # m, elementos de piso y paredes
    paso_tabla=0.05,                  # m, grilla de la tabla de Delta P
    # Huellas para entrenar f_loc (Tabla II)
    huellas_n=49,
    huellas_paso=0.1,
    # Cuerpo
    radio_cuerpo=0.15,
    altura_pie=1.60,
    altura_caido=0.35,
)


# ---------------------------------------------------------------------
# Geometría fija: fotodiodos y superficies de la sala
# ---------------------------------------------------------------------

def fotodiodos(cfg=SENSADO):
    """Posiciones (9, 3) y normales (9, 3) de los fotodiodos del techo."""
    g = cfg['grilla_pd']
    alto = cfg['sala'][2]
    inc = np.radians(cfg['inclinacion_deg'])
    pos, nor = [], []
    for i, x in enumerate(g):
        for j, y in enumerate(g):
            if i == 1 and j == 1:
                pos.append([*cfg['pd_centro'], alto])
                nor.append([0.0, 0.0, -1.0])
                continue
            # dirección horizontal hacia la pared más cercana (o la esquina)
            hx = -1.0 if i == 0 else (1.0 if i == 2 else 0.0)
            hy = -1.0 if j == 0 else (1.0 if j == 2 else 0.0)
            h = np.array([hx, hy]) / np.hypot(hx, hy)
            pos.append([x, y, alto])
            nor.append([np.sin(inc) * h[0], np.sin(inc) * h[1], -np.cos(inc)])
    return np.array(pos), rv.unit(np.array(nor))


def superficies(cfg=SENSADO):
    """Centros, normales, reflectancias y áreas de los elementos de piso y paredes."""
    X, Y, Z = cfg['sala']
    d = cfg['paso_superficie']
    cx = np.arange(d / 2, X, d)
    cy = np.arange(d / 2, Y, d)
    cz = np.arange(d / 2, Z, d)
    E, N, R = [], [], []

    def agregar(puntos, normal, rho):
        E.append(puntos)
        N.append(np.tile(normal, (len(puntos), 1)))
        R.append(np.full(len(puntos), rho))

    gx, gy = np.meshgrid(cx, cy, indexing='ij')
    agregar(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]), [0, 0, 1], cfg['rho_piso'])
    gy, gz = np.meshgrid(cy, cz, indexing='ij')
    agregar(np.column_stack([np.zeros(gy.size), gy.ravel(), gz.ravel()]), [1, 0, 0], cfg['rho_pared'])
    agregar(np.column_stack([np.full(gy.size, X), gy.ravel(), gz.ravel()]), [-1, 0, 0], cfg['rho_pared'])
    gx, gz = np.meshgrid(cx, cz, indexing='ij')
    agregar(np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()]), [0, 1, 0], cfg['rho_pared'])
    agregar(np.column_stack([gx.ravel(), np.full(gx.size, Y), gz.ravel()]), [0, -1, 0], cfg['rho_pared'])
    E, N, R = np.concatenate(E), np.concatenate(N).astype(float), np.concatenate(R)
    return E, N, R, np.full(len(E), d * d)


def ganancia_reflexion(E, N, rho, dA, pd_pos, pd_nor, cfg=SENSADO):
    """
    Ganancia de primer orden H[m, j] del LED al fotodiodo m vía el elemento j,
    sin considerar obstáculos. E, N: (n, 3); devuelve (M, n).
    """
    S = np.array(cfg['led_pos'])
    m = rv.lambertian_order(cfg['semiangulo_led_deg'])
    fov = np.radians(cfg['fov_deg'])
    g = cfg['n_concentrador'] ** 2 / np.sin(fov) ** 2

    v1 = E - S                                         # LED -> elemento
    d1 = np.linalg.norm(v1, axis=-1)
    cos_phi = -v1[:, 2] / d1                           # LED mira hacia abajo
    cos_alpha = np.sum(-v1 * N, axis=-1) / d1          # incidencia en el elemento
    ilum = np.where((cos_phi > 0) & (cos_alpha > 0),
                    (m + 1) / (2 * np.pi * d1 ** 2) * cos_phi ** m * cos_alpha, 0.0)

    v2 = pd_pos[:, None, :] - E[None]                  # elemento -> fotodiodo
    d2 = np.linalg.norm(v2, axis=-1)
    cos_beta = np.sum(v2 * N[None], axis=-1) / d2      # salida desde el elemento
    cos_psi = np.sum(-v2 * pd_nor[:, None, :], axis=-1) / d2
    ve = (cos_beta > 0) & (cos_psi >= np.cos(fov))
    h = (ilum[None] * rho[None] / np.pi * dA[None] * cos_beta
         * cfg['area_pd'] * cos_psi / d2 ** 2 * g)
    return np.where(ve, h, 0.0)


def _ocluye(P0, P1, c, r, h):
    """
    True donde el segmento P0-P1 atraviesa el cilindro vertical de centro c (x, y),
    radio r y altura h (base en el piso). P0, P1 broadcastables a (..., 3).
    """
    a = P0[..., :2] - c
    b = P1[..., :2] - P0[..., :2]
    bb = np.sum(b * b, axis=-1)
    ab = np.sum(a * b, axis=-1)
    aa = np.sum(a * a, axis=-1) - r * r
    with np.errstate(divide='ignore', invalid='ignore'):
        disc = ab * ab - bb * aa
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = np.where(bb > 0, (-ab - sq) / bb, 0.0)
        t2 = np.where(bb > 0, (-ab + sq) / bb, 1.0)
    cruza = np.where(bb > 0, disc > 0, aa < 0)
    lo = np.maximum(t1, 0.0)
    hi = np.minimum(t2, 1.0)
    cruza &= lo < hi
    z0, dz = P0[..., 2], P1[..., 2] - P0[..., 2]
    zmin = np.minimum(z0 + lo * dz, z0 + hi * dz)
    return cruza & (zmin <= h)


def elementos_cuerpo(c, h, cfg=SENSADO, r=None, rho_cabello=None, rho_camisa=None):
    """Elementos de la tapa (cabello) y del manto (camisa) del cilindro."""
    r = cfg['radio_cuerpo'] if r is None else r
    rho_cabello = cfg['rho_cabello'] if rho_cabello is None else rho_cabello
    rho_camisa = cfg['rho_camisa'] if rho_camisa is None else rho_camisa
    n_az = 24
    dz = 0.05
    nz = max(int(np.ceil(h / dz)), 1)
    az = (np.arange(n_az) + 0.5) * 2 * np.pi / n_az
    zs = (np.arange(nz) + 0.5) * h / nz
    A, Z = np.meshgrid(az, zs, indexing='ij')
    nor_m = np.column_stack([np.cos(A.ravel()), np.sin(A.ravel()), np.zeros(A.size)])
    pos_m = np.column_stack([c[0] + r * nor_m[:, 0], c[1] + r * nor_m[:, 1], Z.ravel()])
    da_m = np.full(A.size, 2 * np.pi * r / n_az * h / nz)
    # tapa: anillos concéntricos
    anillos, por_anillo = 4, [6, 12, 18, 24]
    pos_t, da_t = [], []
    for k in range(anillos):
        r0, r1 = r * k / anillos, r * (k + 1) / anillos
        rm = (r0 + r1) / 2
        n = por_anillo[k]
        th = (np.arange(n) + 0.5) * 2 * np.pi / n
        pos_t.append(np.column_stack([c[0] + rm * np.cos(th), c[1] + rm * np.sin(th), np.full(n, h)]))
        da_t.append(np.full(n, np.pi * (r1 ** 2 - r0 ** 2) / n))
    pos_t, da_t = np.concatenate(pos_t), np.concatenate(da_t)
    nor_t = np.tile([0.0, 0.0, 1.0], (len(pos_t), 1))
    E = np.concatenate([pos_m, pos_t])
    N = np.concatenate([nor_m, nor_t])
    rho = np.concatenate([np.full(len(pos_m), rho_camisa), np.full(len(pos_t), rho_cabello)])
    return E, N, rho, np.concatenate([da_m, da_t])


class Sensado:
    """Física del sensado por sombra, con la geometría fija precalculada."""

    def __init__(self, cfg=SENSADO):
        self.cfg = cfg
        self.pd_pos, self.pd_nor = fotodiodos(cfg)
        self.E, self.N, self.rho, self.dA = superficies(cfg)
        self.H0 = ganancia_reflexion(self.E, self.N, self.rho, self.dA, self.pd_pos, self.pd_nor, cfg)
        # Solo importan los elementos que aportan a algún fotodiodo
        util = self.H0.sum(0) > 0
        self.E, self.N, self.rho, self.dA, self.H0 = (self.E[util], self.N[util], self.rho[util],
                                                      self.dA[util], self.H0[:, util])
        self.S = np.array(cfg['led_pos'])
        self.P0 = cfg['potencia_tx'] * self.H0.sum(1)          # línea base de sala vacía [W]

    def potencia(self, c, h, r=None, rho_cabello=None, rho_camisa=None):
        """Potencia óptica [W] en los M fotodiodos con el cuerpo en c = (x, y) y altura h."""
        c = np.asarray(c, float)
        r = self.cfg['radio_cuerpo'] if r is None else r
        # 1-2: caminos de piso y paredes tapados por el cuerpo
        tapa_led = _ocluye(self.S[None], self.E, c, r, h)                       # (n,)
        tapa_pd = _ocluye(self.E[None], self.pd_pos[:, None, :], c, r, h)       # (M, n)
        visible = ~tapa_led[None] & ~tapa_pd
        h_sala = np.sum(self.H0 * visible, axis=1)
        # 3: superficies del propio cuerpo (convexo: basta el test de orientación)
        Eb, Nb, rb, dAb = elementos_cuerpo(c, h, self.cfg, r, rho_cabello, rho_camisa)
        h_cuerpo = ganancia_reflexion(Eb, Nb, rb, dAb, self.pd_pos, self.pd_nor, self.cfg).sum(1)
        return self.cfg['potencia_tx'] * (h_sala + h_cuerpo)

    def sigma_ruido(self, P):
        """Desviación del ruido de corriente shot + térmico [A] en el ancho de banda."""
        c = self.cfg
        i = c['responsividad'] * np.asarray(P)
        var = (2 * Q_E * i * c['ancho_banda']
               + 4 * K_B * c['temperatura'] * c['ancho_banda'] / c['r_carga'])
        return np.sqrt(var)


# ---------------------------------------------------------------------
# Tabla de Delta P y lectura interpolada
# ---------------------------------------------------------------------

def _calcular_tabla(args):
    cfg, xs, ys, h = args
    s = Sensado(cfg)
    out = np.empty((len(xs), len(ys), len(s.P0)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            out[i, j] = s.P0 - s.potencia((x, y), h)
    return out


def tabla_delta_p(ruta=None, cfg=SENSADO, procesos=2):
    """
    Delta P [W] en una grilla de posiciones del cuerpo para las alturas de pie y
    caído. Se guarda en `ruta` (npz) para no recalcularla.
    """
    if ruta is not None and Path(ruta).exists():
        z = np.load(ruta)
        return dict(xs=z['xs'], ys=z['ys'], alturas=z['alturas'], dP=z['dP'], P0=z['P0'])
    paso = cfg['paso_tabla']
    xs = np.round(np.arange(0.0, cfg['sala'][0] + 1e-9, paso), 6)
    ys = np.round(np.arange(0.0, cfg['sala'][1] + 1e-9, paso), 6)
    alturas = np.array([cfg['altura_pie'], cfg['altura_caido']])
    tareas = []
    for h in alturas:
        for bloque in np.array_split(xs, procesos * 4):
            tareas.append((cfg, bloque, ys, h))
    if procesos > 1:
        from multiprocessing import Pool
        with Pool(procesos) as pool:
            partes = pool.map(_calcular_tabla, tareas)
    else:
        partes = [_calcular_tabla(t) for t in tareas]
    k = len(tareas) // len(alturas)
    dP = np.stack([np.concatenate(partes[a * k:(a + 1) * k], axis=0) for a in range(len(alturas))])
    P0 = Sensado(cfg).P0
    if ruta is not None:
        np.savez_compressed(ruta, xs=xs, ys=ys, alturas=alturas, dP=dP, P0=P0)
    return dict(xs=xs, ys=ys, alturas=alturas, dP=dP, P0=P0)


def interpolar(tabla, xy, idx_altura):
    """Delta P bilineal en las posiciones xy (T, 2) para la altura de la tabla idx_altura."""
    xs, ys = tabla['xs'], tabla['ys']
    G = tabla['dP'][idx_altura]
    x = np.clip(xy[:, 0], xs[0], xs[-1] - 1e-9)
    y = np.clip(xy[:, 1], ys[0], ys[-1] - 1e-9)
    paso = xs[1] - xs[0]
    i = np.floor((x - xs[0]) / paso).astype(int)
    j = np.floor((y - ys[0]) / paso).astype(int)
    fx = ((x - xs[i]) / paso)[:, None]
    fy = ((y - ys[j]) / paso)[:, None]
    return ((1 - fx) * (1 - fy) * G[i, j] + fx * (1 - fy) * G[i + 1, j]
            + (1 - fx) * fy * G[i, j + 1] + fx * fy * G[i + 1, j + 1])


def lecturas(sensado, tabla, body, body_h, rng, cfg=SENSADO):
    """
    Delta P medido [W] (T, M) a lo largo de un episodio. Con el cuerpo de pie o
    ya caído se interpola la tabla; en los cuadros de transición de una caída se
    usa la física completa. Incluye ruido shot + térmico.
    """
    T = len(body)
    dP = np.empty((T, len(tabla['P0'])))
    pie = np.isclose(body_h, cfg['altura_pie'])
    caido = np.isclose(body_h, cfg['altura_caido'])
    if pie.any():
        dP[pie] = interpolar(tabla, body[pie], 0)
    if caido.any():
        dP[caido] = interpolar(tabla, body[caido], 1)
    for t in np.flatnonzero(~pie & ~caido):
        dP[t] = sensado.P0 - sensado.potencia(body[t], body_h[t])
    P = tabla['P0'][None] - dP
    sigma = sensado.sigma_ruido(P) / cfg['responsividad']       # en potencia óptica
    return dP + rng.normal(0.0, 1.0, dP.shape) * sigma


def caracteristicas(dP, P0):
    """Entrada de f_loc: cambio relativo respecto de la sala vacía, en por mil."""
    return 1e3 * dP / P0[None]
