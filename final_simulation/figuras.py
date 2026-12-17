"""
figuras.py — Figuras de diagnóstico de la simulación final.

Requiere haber corrido ejecutar.py (usa tabla_sombra.npz, floc.pt y
cnn_gru_*.pt). Escribe en figuras/:
  sensado_sombra.pdf   fotodiodos, una huella y el error de localización
  puntaje_caida.pdf    puntaje combinado de las tres fuentes en una caída
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import evaluacion_final as ev
import fuentes as fu
import modelo_final as mdl
import sim_final as sim
import sombra as so

AQUI = Path(__file__).resolve().parent
FIG = AQUI / 'figuras'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.bbox': 'tight'})
COLOR = {'terminal': '#7b5cc4', 'terminal_ir': '#d4771f', 'sombra': '#0092a8'}
NOMBRE = {'terminal': 'Terminal, exact position', 'terminal_ir': 'Terminal + IR uplink',
          'sombra': 'Device-free (shadow)'}


def figura_sensado(tabla, sensado, floc):
    rng = np.random.default_rng(1)
    g = np.arange(0.35, 4.66, 0.1)          # a medio camino entre huellas: el peor caso
    gx, gy = np.meshgrid(g, g, indexing='ij')
    pos = np.column_stack([gx.ravel(), gy.ravel()])
    dP = so.interpolar(tabla, pos, 0)
    sig = sensado.sigma_ruido(tabla['P0'][None] - dP) / so.SENSADO['responsividad']
    est = fu.localizar(floc, dP + rng.normal(0, 1, dP.shape) * sig, tabla['P0'])
    err = 100 * np.linalg.norm(est - pos, axis=1).reshape(gx.shape)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    a = ax[0]
    a.scatter(*sensado.pd_pos[:, :2].T, marker='s', s=40, color='k', label='Ceiling photodiodes')
    for p, n in zip(sensado.pd_pos, sensado.pd_nor):
        a.arrow(p[0], p[1], 3 * n[0], 3 * n[1], head_width=0.08, color='k', lw=0.8)
    a.scatter(2.5, 2.5, marker='*', s=150, color='#d4771f', label='LED', zorder=3)
    a.scatter(*sim.POI.T, s=18, color='#7d8590', label='Habitual places')
    a.plot([0, 0], [1.5, 3.5], color='k', lw=5, solid_capstyle='butt')
    a.text(0.08, 3.6, 'IRS', fontsize=8)
    a.set(xlim=(0, 5), ylim=(0, 5), aspect='equal', xlabel='x [m]', ylabel='y [m]',
          title='Layout (arrows: 10° tilt, exaggerated)')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7)

    xs = tabla['xs']
    im = ax[1].imshow(1e3 * tabla['dP'][0][:, :, 0].T / tabla['P0'][0], origin='lower',
                      extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap='viridis')
    ax[1].scatter(*sensado.pd_pos[0, :2], marker='s', color='w', s=30)
    fig.colorbar(im, ax=ax[1], label=r'$\Delta P_1/P_{0,1}$ [‰]', shrink=0.85)
    ax[1].set(xlabel='x [m]', ylabel='y [m]', title='Shadow on photodiode 1 (white)')

    im = ax[2].imshow(err.T, origin='lower', extent=[g[0], g[-1], g[0], g[-1]], cmap='magma_r',
                      vmin=0, vmax=max(5.0, np.percentile(err, 99)))
    fig.colorbar(im, ax=ax[2], label='Localization error [cm]', shrink=0.85)
    ax[2].set(xlabel='x [m]', ylabel='y [m]',
              title=f'$f_{{loc}}$ error between fingerprints (mean {err.mean():.1f} cm)')
    fig.tight_layout()
    fig.savefig(FIG / 'sensado_sombra.pdf')
    fig.savefig(FIG / 'sensado_sombra.png', dpi=150)
    plt.close(fig)


def figura_caida(tabla, sensado, floc, modelos):
    e = sim.generar(5000, 1, 'caida')[0]
    rng = np.random.default_rng(6000)
    fuentes = {'terminal': fu.terminal_exacto(e), 'terminal_ir': fu.terminal_ir(e),
               'sombra': fu.sin_dispositivo(e, sensado, tabla, floc, rng)}
    cal = sim.generar(3000, 40)
    cal_src = {'terminal': [fu.terminal_exacto(x) for x in cal],
               'terminal_ir': [fu.terminal_ir(x) for x in cal],
               'sombra': [fu.sin_dispositivo(x, sensado, tabla, floc, rng) for x in cal]}
    t = (np.arange(len(e['body'])) - e['t_ev']) * sim.CFG['dt']
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6), sharex=True)
    for k, (f, o) in enumerate(fuentes.items()):
        m = modelos['terminal' if f == 'terminal_ir' else f]
        s = ev.puntajes(o, m)
        tau = ev.umbral_calibrado([ev.puntajes(x, m) for x in cal_src[f]], 'cnn_gru')
        ev.combinar([s], tau)
        ax[k].plot(t, s['combinado'], color=COLOR[f], lw=1.2)
        ax[k].axhline(1.0, color='k', lw=0.8, ls='--')
        ax[k].axvspan(0, 10, color='#eeeeee', zorder=0)
        ax[k].set_ylabel('Score / threshold')
        ax[k].set_title(NOMBRE[f], loc='left', fontsize=9)
        ax[k].set_ylim(0, 3)
    ax[-1].set_xlim(-20, 20)
    ax[-1].set_xlabel('Time since the fall [s]  (shaded: 10 s detection window)')
    fig.tight_layout()
    fig.savefig(FIG / 'puntaje_caida.pdf')
    fig.savefig(FIG / 'puntaje_caida.png', dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    FIG.mkdir(exist_ok=True)
    tabla = so.tabla_delta_p(AQUI / 'tabla_sombra.npz')
    sensado = so.Sensado()
    floc = fu.MLPLoc(len(tabla['P0'])); floc.load_state_dict(torch.load(AQUI / 'floc.pt')); floc.eval()
    modelos = {}
    for f in ['terminal', 'sombra']:
        modelos[f] = mdl.CNNGRU(); modelos[f].load_state_dict(torch.load(AQUI / f'cnn_gru_{f}.pt'))
        modelos[f].eval()
    figura_sensado(tabla, sensado, floc)
    figura_caida(tabla, sensado, floc, modelos)
    print('Figuras en', FIG)


if __name__ == '__main__':
    main()
