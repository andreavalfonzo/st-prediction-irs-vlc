"""
Wearable with infrared uplink vs. shadow-based sensing.

Compares two ways of giving the edge controller the occupant's position:

  A) Wearable with IR uplink: a LiFi user device carried by the occupant
     reports the occupant's horizontal position and its own height through an
     infrared uplink to the receiver of the LiFi access point. When the uplink
     drops (body blockage, device orientation, field of view), the controller
     keeps the last report.
  B) Shadow-based sensing (the system in the paper): the infrastructure
     estimates the horizontal position of the body; always available, no
     device on the occupant.

Every new parameter comes from a published reference (see IR and the
references below); the scenario, occupant, predictor and alert protocol are
those of `monitoreo_aal.ipynb`, reused without changes.

References
  [C19] C. Chen, D. A. Basnayaka, A. A. Purwita, X. Wu and H. Haas, "Physical
        layer performance evaluation of wireless infrared-based LiFi uplink,"
        arXiv:1904.13163, 2019; extended as "Wireless infrared-based LiFi uplink
        transmission with link blockage and random device orientation," IEEE
        Trans. Commun., vol. 69, no. 2, pp. 1175-1188, 2021.
  [C20] C. Chen, S. Fu, X. Jian, M. Liu, X. Deng and Z. Ding, "NOMA for
        energy-efficient LiFi-enabled bidirectional IoT communication,"
        arXiv:2005.10104, 2020.
  [KN04] T. Komine and M. Nakagawa, "Fundamental analysis for visible-light
        communication system using LED lights," IEEE Trans. Consum. Electron.,
        vol. 50, no. 1, pp. 100-107, 2004.

Usage (from this folder):
    python wearable_comparison.py                 # full run, uses the paper weights
    python wearable_comparison.py --quick         # 10 episodes per test set, to check that it runs
    python wearable_comparison.py --retrain-stale # variant: model trained on stale reports

Outputs: wearable_comparison_results.json, WEARABLE_COMPARISON_RESULTS.md and
figuras/wearable_comparison.{pdf,png}. See README_WEARABLE_COMPARISON.md.
"""
import argparse
import json
import os
import time
from pathlib import Path
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistics import NormalDist

route = Path(__file__).resolve().parent.parent
sys.path.append(str(route / "monitoreo_aal"))

import ris_vlc as rv
import sim_aal as sim
import modelo_aal as mdl
import evaluacion_aal as ev

CFG = sim.CFG
SEEDS = dict(train=1000, val=2000, calibration=3000, test_normal=4000, test_anomaly=5000)
N = dict(train=160, val=40, calibration=40, test_normal=40, test_anomaly=40)

# Event keys used by sim_aal -> English keys used in the outputs
EVENT = {'caida': 'fall', 'detencion': 'prolonged_stop',
         'deambulacion': 'wandering', 'marcha_lenta': 'slow_gait'}

# ---------------------------------------------------------------------
# IR uplink and user-device parameters, each with its source
# ---------------------------------------------------------------------
K_B = 1.380649e-23
IR = dict(
    led_power_w=0.44,              # [C19] Table I: LED maximum optical power, 440 mW
    led_semiangle_deg=60.0,        # [C19] Table III: LED half-power semi-angle
    rx_fov_deg=50.0,               # [C19] Table III: receiver field of view
    rx_refractive_index=1.5,       # [C19] Table III: concentrator refractive index
    rx_area_m2=7.1e-6,             # [C19] Table I: PD physical area, 7.1 mm^2
    rx_position=(2.5, 2.5, 3.0),   # [C19] AP at za = 3 m, detector facing down;
                                   #   here the AP is the luminaire of the scenario
    apd_gain=10.0,                 # [C19] Table I: APD gain
    responsivity_a_w=0.4,          # [C20] Table I: infrared PD responsivity
    temperature_k=290.0,           # [C19] Table III: absolute temperature
    load_resistor_ohm=50.0,        # [C19] Table III: receiver load resistor
    bandwidth_hz=100e6,            # [C19] fixed modulation bandwidth case, 100 MHz
    target_ber=3.8e-3,             # [C19] Table I: target BER
    ue_height_standing_m=1.25,     # [C19] Table III: UE height, standing
    ue_height_sitting_m=0.75,      # [C19] Table III: UE height, sitting
    ue_user_distance_m=0.3,        # [C19] Table III: UE-to-user-blocker distance
    elevation_mean_deg=29.78,      # [C19] Laplace elevation of the UE, standing: mean
    elevation_std_deg=7.87,        # [C19] Laplace elevation of the UE, standing: std
    seed=7000,
)
# Thermal noise variance, [C19]: N0/2 = 4 kB T / RL over the bandwidth
IR['noise_var_a2'] = 4 * K_B * IR['temperature_k'] / IR['load_resistor_ohm'] * IR['bandwidth_hz']
# OOK with SNR = (R h P)^2 / sigma^2 has BER = Q(sqrt(SNR)) [KN04]; the report is
# received when the BER is at most the target BER of [C19]
IR['snr_min_db'] = float(10 * np.log10(NormalDist().inv_cdf(1 - IR['target_ber']) ** 2))

# Not a parameter: a sensitivity sweep over the fraction of time the wearable is
# not worn or not charged, for which no published value was found.
P_ABSENCE = [0.0, 0.1, 0.2, 0.3, 0.5]


# ---------------------------------------------------------------------
# A) IR uplink and wearable observation
# ---------------------------------------------------------------------

def _ir_scenario(ir=IR):
    # The APD gain multiplies the photocurrent, so it enters as R * G
    return rv.Escenario(semiangulo_deg=ir['led_semiangle_deg'], potencia=ir['led_power_w'],
                        fov_deg=ir['rx_fov_deg'], n_refr=ir['rx_refractive_index'],
                        area_pd=ir['rx_area_m2'], t_filtro=1.0,
                        responsividad=ir['responsivity_a_w'] * ir['apd_gain'],
                        ruido_var=ir['noise_var_a2'])


def uplink_snr(e, ue_pos, ue_normal, ir=IR):
    """SNR [dB] at the AP receiver at each interval (-inf when blocked or outside the FOV)."""
    sc = _ir_scenario(ir)
    rx = np.array(ir['rx_position'], float)
    down = np.array([0.0, 0.0, -1.0])
    out = np.full(len(ue_pos), -np.inf)
    for t in range(len(ue_pos)):
        if rv.bloquea_los(ue_pos[t], rx, [*e['body'][t], 0.0],
                          radio=CFG['body_radius'], altura=e['body_h'][t]):
            continue
        sc.led_pos = ue_pos[t]
        sc.led_normal = ue_normal[t]
        h = float(rv.ganancia_los(sc, rx, down))
        if h > 0:
            out[t] = 10 * np.log10(rv.snr(sc, h))
    return out


def ue_pose(e, rng, ir=IR):
    """
    Pose of the user device as in [C19]: at ue_user_distance_m from the user,
    at the standing UE height, facing the user (the transmitter is on the front
    of the device and the user looks at the screen), with a Laplace elevation
    angle. During and after a fall the device follows the terminal model of the
    paper code (sim_aal).
    """
    T = len(e['body'])
    hd = np.column_stack([np.cos(e['heading']), np.sin(e['heading'])])
    pos = np.column_stack([e['body'] + ir['ue_user_distance_m'] * hd,
                           np.full(T, ir['ue_height_standing_m'])])
    b = np.radians(ir['elevation_std_deg']) / np.sqrt(2)          # Laplace scale, [C19]
    alpha = np.clip(rng.laplace(np.radians(ir['elevation_mean_deg']), b, T), 0.0, np.pi / 2)
    nrm = np.column_stack([-np.sin(alpha)[:, None] * hd, np.cos(alpha)])
    fallen = e['dev'][:, 2] < CFG['device_height'] - 1e-6
    pos[fallen] = e['dev'][fallen]
    nrm[fallen] = e['dev_normal'][fallen]
    return pos, rv.unit(nrm)


def wearable_observation(e, rng, ir=IR):
    """
    Episode as seen by the controller when the position arrives over the IR
    uplink. The device reports the occupant's (x, y) position, with the same
    error as shadow sensing (Table: position estimation noise), and its own
    height. Without a report, the last one is kept.
    """
    pos, nrm = ue_pose(e, rng, ir)
    snr_db = uplink_snr(e, pos, nrm, ir)
    ok = snr_db >= ir['snr_min_db']
    measured = (np.column_stack([e['body'], pos[:, 2]])
                + rng.normal(0, CFG['pos_noise'], pos.shape))
    rep = np.empty_like(measured)
    last = measured[0]                      # initial pairing
    for t in range(len(measured)):
        if ok[t]:
            last = measured[t]
        rep[t] = last
    w = dict(e)
    w.update(obs=rep[:, :2], obs_z=rep[:, 2], uplink_ok=ok, snr_db=snr_db)
    return w


def to_wearable(eps, seed):
    rng = np.random.default_rng(seed)
    return [wearable_observation(e, rng) for e in eps]


def height_score(w, ir=IR, cfg=CFG):
    """
    Rule only the wearable allows: seconds with the reported device height below
    the sitting UE height of [C19]. It alerts after one score window W.
    """
    s = np.zeros(len(w['obs_z']))
    count = 0.0
    for t, z in enumerate(w['obs_z']):
        count = count + cfg['dt'] if z < ir['ue_height_sitting_m'] else 0.0
        s[t] = count
    return s


# ---------------------------------------------------------------------
# Alert
# ---------------------------------------------------------------------

def residual_scores(e, model):
    pm = mdl.predicciones_modelo(model, e)
    return dict(pm=pm, cnn_gru=mdl.suavizar(mdl.residuo(pm, e['obs'])))


def evaluate_alert(norm_eps, anom, sc_norm, sc_an, thresholds):
    """Same protocol as the notebook: calibrated threshold, false alarms/h, detection within 10 s."""
    all_eps = norm_eps + sum(anom.values(), [])
    all_sc = sc_norm + sum(sc_an.values(), [])
    res = {}
    for method, tau in thresholds.items():
        fa = ev.falsas_por_hora(all_eps, all_sc, method, tau)
        res[method] = dict(threshold=float(tau), false_alarms_per_hour=float(fa))
        for a in sim.ANOMALIAS:
            d, delays = ev.deteccion(anom[a], sc_an[a], method, tau)
            res[method][EVENT[a]] = dict(
                detection=float(d), median_delay_s=float(np.median(delays)) if delays else None)
    return res


def uplink_stats(ws, from_event=False):
    """Share of intervals without a report and mean/max outage duration [s]."""
    lost, outages = [], []
    for w in ws:
        ok = w['uplink_ok'][w['t_ev']:] if from_event else w['uplink_ok']
        lost.append(~ok)
        run = 0
        for v in ~ok:
            if v:
                run += 1
            elif run:
                outages.append(run); run = 0
        if run:
            outages.append(run)
    p = np.concatenate(lost)
    return dict(no_report_pct=float(100 * p.mean()),
                mean_outage_s=float(np.mean(outages) * CFG['dt']) if outages else 0.0,
                max_outage_s=float(np.max(outages) * CFG['dt']) if outages else 0.0)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='10 episodes per test set')
    ap.add_argument('--out', default='.')
    ap.add_argument('--retrain-stale', action='store_true',
                    help='train the wearable model on reports held during uplink outages')
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    out = Path(args.out); (out / 'figures').mkdir(parents=True, exist_ok=True)
    n = {k: (10 if args.quick and k not in ('train', 'val') else v) for k, v in N.items()}
    t_start = time.time()

    # --- Data: same trajectories as the paper -----------------------------
    cal = sim.generar(SEEDS['calibration'], n['calibration'])
    norm_eps = sim.generar(SEEDS['test_normal'], n['test_normal'])
    anom = {a: sim.generar(SEEDS['test_anomaly'] + i, n['test_anomaly'], a)
            for i, a in enumerate(sim.ANOMALIAS)}
    print('Simulating IR uplink...', flush=True)
    cal_w = to_wearable(cal, IR['seed'] + 3)
    norm_w = to_wearable(norm_eps, IR['seed'] + 4)
    anom_w = {a: to_wearable(anom[a], IR['seed'] + 50 + i) for i, a in enumerate(sim.ANOMALIAS)}

    # --- B) Paper model (shadow sensing) ----------------------------------
    m_s = mdl.CNNGRU(); m_s.load_state_dict(torch.load('../monitoreo_aal/cnn_gru_aal.pt')); m_s.eval()

    # --- A) Wearable model --------------------------------------------------
    # With fresh reports the device delivers the body position with the same
    # error as shadow sensing, so a model trained only on fresh reports is the
    # paper model. --retrain-stale instead trains on the reports held during
    # outages, to show the effect of that choice.
    if args.retrain_stale:
        m_w = mdl.CNNGRU()
        weights = Path('cnn_gru_wearable_stale.pt')
        if weights.exists():
            m_w.load_state_dict(torch.load(weights))
        else:
            print('Training on stale reports (~10 min on CPU)...', flush=True)
            tr_w = to_wearable(sim.generar(SEEDS['train'], N['train']), IR['seed'] + 1)
            va_w = to_wearable(sim.generar(SEEDS['val'], N['val']), IR['seed'] + 2)
            Xtr, Ytr = mdl.ventanas(tr_w, stride=4)
            Xva, Yva = mdl.ventanas(va_w, stride=5)
            mdl.entrenar(m_w, Xtr, Ytr, Xva, Yva, epocas=12, seed=0)
            torch.save(m_w.state_dict(), weights)
        m_w.eval()
    else:
        m_w = m_s

    # --- Scores -------------------------------------------------------------
    print('Computing scores...', flush=True)
    W_SAMPLES = 10                                    # score window W = 1 s (paper)

    def score_shadow(e):
        s = residual_scores(e, m_s); s['rule'] = mdl.puntaje_inmovilidad(e); return s

    window = CFG['history'] + CFG['horizon'] + W_SAMPLES   # samples the score uses at t

    def score_wearable(w):
        s = residual_scores(w, m_w)
        ok = w['uplink_ok']
        fresh = np.array([ok[max(0, t - window):t + 1].all() for t in range(len(ok))])
        s['cnn_gru_unmasked'] = s['cnn_gru']
        # Without fresh reports the residual is unreliable: the alert is suspended
        s['cnn_gru'] = np.where(fresh, s['cnn_gru'], np.nan)
        s['fresh'] = fresh
        s['height'] = height_score(w); return s

    S = dict(cal=[score_shadow(e) for e in cal], norm=[score_shadow(e) for e in norm_eps],
             an={a: [score_shadow(e) for e in anom[a]] for a in anom})
    W = dict(cal=[score_wearable(w) for w in cal_w], norm=[score_wearable(w) for w in norm_w],
             an={a: [score_wearable(w) for w in anom_w[a]] for a in anom_w})

    tau_s = {'cnn_gru': ev.umbral_calibrado(cal, S['cal'], 'cnn_gru'), 'rule': 3.0}
    tau_w = {'cnn_gru': ev.umbral_calibrado(cal_w, W['cal'], 'cnn_gru'),
             'cnn_gru_unmasked': ev.umbral_calibrado(cal_w, W['cal'], 'cnn_gru_unmasked'),
             'height': W_SAMPLES * CFG['dt']}
    alert_s = evaluate_alert(norm_eps, anom, S['norm'], S['an'], tau_s)
    alert_w = evaluate_alert(norm_w, anom_w, W['norm'], W['an'], tau_w)

    # Combined wearable: alert when the residual OR the height rule exceeds its threshold
    def combine(lst):
        for s in lst:
            s['combined'] = np.fmax(np.nan_to_num(s['cnn_gru'], nan=0) / tau_w['cnn_gru'],
                                    s['height'] / tau_w['height'])
    combine(W['cal']); combine(W['norm']); [combine(v) for v in W['an'].values()]
    alert_w.update(evaluate_alert(norm_w, anom_w, W['norm'], W['an'], {'combined': 1.0}))

    # Wearable absence: no reports during that time, hence no possible detection
    absence = {}
    for p in P_ABSENCE:
        absence[str(p)] = {
            'shadow': {EVENT[a]: alert_s['cnn_gru'][EVENT[a]]['detection'] for a in sim.ANOMALIAS},
            'wearable': {EVENT[a]: (1 - p) * alert_w['combined'][EVENT[a]]['detection']
                         for a in sim.ANOMALIAS}}

    uplink = {'normal': uplink_stats(norm_w)}
    for a in sim.ANOMALIAS:
        uplink[EVENT[a] + '_after_event'] = uplink_stats(anom_w[a], from_event=True)
    snr_ok = np.concatenate([w['snr_db'] for w in norm_w])
    uplink['normal_snr_db_median_when_received'] = float(np.median(snr_ok[np.isfinite(snr_ok)]))

    suspended = float(100 * (1 - np.concatenate([s['fresh'] for s in W['norm']]).mean()))
    res = dict(
        ir_parameters=IR, episodes=n, p_absence=P_ABSENCE,
        wearable_model='retrained_on_stale_reports' if args.retrain_stale else 'fresh_reports',
        alert_suspended_pct=suspended, uplink=uplink,
        alert=dict(shadow=alert_s, wearable=alert_w),
        detection_with_absence=absence, seconds=time.time() - t_start)
    json.dump(res, open(out / 'wearable_comparison_results.json', 'w'), indent=1)
    figure(res, out / 'figures' / 'wearable_comparison')
    (out / 'WEARABLE_COMPARISON_RESULTS.md').write_text(report(res), encoding='utf-8')
    print(report(res))
    print(f'Done in {time.time() - t_start:.0f} s')


# ---------------------------------------------------------------------
# Figure and report
# ---------------------------------------------------------------------

LABEL = {'fall': 'Fall', 'prolonged_stop': 'Prolonged stop',
         'wandering': 'Wandering', 'slow_gait': 'Slow gait'}
MAIN_EVENTS = ['fall', 'prolonged_stop', 'wandering']


def figure(res, stem):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'legend.frameon': False})
    col = {'fall': '#c2427e', 'prolonged_stop': '#d4771f', 'wandering': '#7b5cc4'}
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ps = np.array(res['p_absence'])
    for a in MAIN_EVENTS:
        w = [100 * res['detection_with_absence'][str(p)]['wearable'][a] for p in ps]
        s = 100 * res['alert']['shadow']['cnn_gru'][a]['detection']
        ax.plot(100 * ps, w, color=col[a], marker='o', ms=4, label=f'{LABEL[a]} — wearable + IR')
        ax.axhline(s, color=col[a], ls='--', lw=1, label=f'{LABEL[a]} — shadow sensing')
    ax.set(xlabel='Time without the wearable worn or charged [%]',
           ylabel='Events detected within 10 s [%]', ylim=(0, 103))
    ax.legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(f'{stem}.pdf', bbox_inches='tight'); fig.savefig(f'{stem}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def report(res):
    S, W = res['alert']['shadow'], res['alert']['wearable']
    f = lambda v: f'{100 * v:.0f}%'
    d = lambda r: '—' if r is None else f'{r:.1f} s'
    ev_keys = [EVENT[a] for a in sim.ANOMALIAS]
    up = res['uplink']
    L = ['# Wearable with IR uplink vs. shadow sensing — results', '',
         f"Test episodes per set: {res['episodes']['test_normal']}. "
         'Same trajectories and protocol as `monitoreo_aal.ipynb`. '
         'Parameters and sources: README_WEARABLE_COMPARISON.md.', '',
         '## IR uplink', '',
         f"- No report under normal motion: {up['normal']['no_report_pct']:.1f}% of the time; "
         f"mean outage {up['normal']['mean_outage_s']:.1f} s, longest {up['normal']['max_outage_s']:.1f} s.",
         f"- Median SNR when a report is received: {up['normal_snr_db_median_when_received']:.1f} dB "
         f"(threshold {res['ir_parameters']['snr_min_db']:.1f} dB).",
         f"- After a fall: {up['fall_after_event']['no_report_pct']:.1f}% without a report.",
         f"- Residual suspended for lack of fresh reports: {res['alert_suspended_pct']:.1f}% of normal time.", '',
         '## Alert (wearable always worn)', '',
         '| Detector | False alarms/h | Fall | Prolonged stop | Wandering | Slow gait |',
         '|---|---|---|---|---|---|']
    rows = [('Shadow + CNN–GRU residual (paper)', S['cnn_gru']), ('Shadow + immobility rule', S['rule']),
            ('Wearable + CNN–GRU residual, outages not discarded', W['cnn_gru_unmasked']),
            ('Wearable + CNN–GRU residual, suspended during outages', W['cnn_gru']),
            ('Wearable + height rule', W['height']),
            ('Wearable combined (residual or height)', W['combined'])]
    for name, r in rows:
        L.append(f"| {name} | {r['false_alarms_per_hour']:.1f} | " + ' | '.join(
            f"{f(r[a]['detection'])} ({d(r[a]['median_delay_s'])})" for a in ev_keys) + ' |')
    L += ['', 'Median delay in parentheses. Detection within 10 s.', '',
          '## Detection vs. time without the wearable (combined wearable vs. shadow)', '',
          '| Without wearable | Fall | Prolonged stop | Wandering |', '|---|---|---|---|']
    for p in res['p_absence']:
        a = res['detection_with_absence'][str(p)]
        L.append(f'| {100 * p:.0f}% | ' + ' | '.join(
            f"{f(a['wearable'][k])} vs {f(a['shadow'][k])}" for k in MAIN_EVENTS) + ' |')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()