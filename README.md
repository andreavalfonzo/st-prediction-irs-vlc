# Final simulation — LatinIoT 2027

Simulation code for the paper *IoT-Enabled Device-Free Anomaly Detection Using Body-Induced Shadows in VLC Systems*: it generates Table III (event detection with the three position sources) and the data-link results.

## How to run

```bash
pip install numpy torch matplotlib
cd simulacion_final
python ejecutar.py            # full run
python ejecutar.py --rapido   # check that everything runs (~1 min)
python figuras.py             # diagnostic figures (after ejecutar.py)
```

The first run takes ~25 min on a 2-core CPU:

| Step | Time | Saved to |
|---|---|---|
| Shadow table (full physics on a 5 cm grid) | ~2 min | `tabla_sombra.npz` |
| Localization MLP $f_{loc}$ | ~1 min | `floc.pt` |
| CNN–GRU with the terminal position | ~8 min | `cnn_gru_terminal.pt` |
| CNN–GRU with the shadow-estimated position | ~8 min | `cnn_gru_sombra.pt` |
| Scores, alerts and link | ~5 min | — |

Subsequent runs reuse these files. Delete them to recompute.

**Outputs:** `resultados_final.json` (all the numbers) and `RESULTADOS.md` (Table III, comparison with the first version of the paper, all detectors and the link).

## Results

Detector: CNN–GRU residual + immobility rule, detection within 10 s (40 episodes per event). Full details in [`RESULTADOS.md`](RESULTADOS.md).

| Case / source | Err. 1 s | FA/h | Fall | Stop | Wand. | Slow |
|---|---|---|---|---|---|---|
| 1: terminal, baseline | 8.8 cm | 0.7 | 80% | 98% | 50% | 0% |
| 1: terminal + IR | 7.0 cm | 0.7 | 25% | 82% | 15% | 0% |
| 2: device-free | 5.9 cm | 0.7 | 100% | 100% | 92% | 0% |

- Shadow-based localization error: 1.3 cm.
- IR link: no report 54.3% of the time; detectors suspended 73.1% of the time. Without suspension, τ rises to 0.89 m and no event is detected.
- Fall detection delay (median): 4.8 s with the exact terminal; 0.4 s device-free.
- Data link, normal movement: 9.77 bits/s/Hz device-free and 10.14 bits/s/Hz with the exact terminal position. After a fall: 0.87 bits/s/Hz device-free.

![Shadow sensing](figuras/sensado_sombra.png)

## Files

| File | Contents |
|---|---|
| `ris_vlc.py` | VLC channel model + mirror-based IRS. **Unchanged** from `monitoreo_aal/`. |
| `sim_final.py` | Occupant routine, events (fall, stop, wandering, slow gait) and terminal pose. |
| `sombra.py` | Shadow sensing: first-order reflection, 9 ceiling photodiodes, $\Delta P$ table. |
| `fuentes.py` | The three sources of $\tilde{\mathbf p}_t$ (eq. 6): exact terminal, terminal + IR link, shadow + $f_{loc}$. |
| `modelo_final.py` | CNN–GRU (60,492 parameters), residual $r_t$, score $s_t$, baseline detectors. |
| `evaluacion_final.py` | Thresholds, false alarms/h, 10 s detection, prediction error and link. |
| `ejecutar.py` | Runs everything and writes the results. |
| `figuras.py` | Diagnostic figures in `figuras/`. |

## What it simulates

**Scenario (Table II).** 5×5×3 m room, 20 W LED at the center of the ceiling, 100-mirror panel (2×1 m) on the x = 0 wall, actuators with ±80° range and 120°/s speed. 90 s episodes with decisions every 100 ms.

**Occupant.** Walks between five usual locations at 0.55–0.75 m/s and turns at no more than 156.75°/s [18]. Modeled as a cylinder 0.15 m in radius and 1.6 m tall. In a fall, the cylinder moves 0.5–0.8 m and drops to 0.35 m.

**Terminal.** Held 0.3 m in front of the body at a height of 1.25 m, with Laplace-distributed elevation (29.78°, 7.87°) [14]. Since it follows the body's orientation, it traces an arc around the body when turning. In a fall it ends up on the floor (0.2 m), tilted 60–90°.

**Position sources (eq. 6).**
1. *Terminal, baseline:* exact (x, y) position of the terminal.
2. *Terminal + IR:* the terminal reports its position over an IR link to the receiver next to the luminaire (Table II). If the SNR falls below 8.5 dB, the controller keeps the last report, and the detectors are suspended until there are fresh reports across their whole window (L + F + W = 3 s).
3. *Device-free:* $\Delta\mathbf P_t = \mathbf P_0 - \mathbf P_t$ at the 9 ceiling photodiodes and $\tilde{\mathbf p}_t = f_{loc}(\Delta\mathbf P_t)$.

**Shadow sensing (`sombra.py`).** First-order diffuse reflection LED → surface → photodiode [13], [16], with floor (ρ = 0.45), walls (0.8), hair (cylinder top, 0.6) and shirt (cylinder side, 0.3). The body blocks LED → surface and surface → photodiode paths, and adds its own surfaces. The photodiodes (1 cm², 85° FOV, n = 1.5, 1 A/W) sit on a 3×3 ceiling grid; the eight outer ones are tilted 10° toward the nearest wall. Shot + thermal noise at 5 Hz. $f_{loc}$ is an MLP (256–128–64) trained on the fingerprints of 49×49 positions (0.1 m step).

**Prediction and alerting.** One CNN–GRU per source (the terminal + IR source uses the terminal model, trained on fresh reports), trained on 160 normal episodes and validated on 40. The threshold τ is the maximum score over 1 h of normal history (40 episodes). An alert fires if $s_t \ge \tau$ or if the immobility rule reaches 3 s. Each test set has 40 episodes per event.

**Link.** Rate from the IM/DD bound $C = \tfrac12\log_2(1 + \tfrac{e}{2\pi}\gamma)$. The mirrors point at:
- *ideal:* the exact terminal position at t+1;
- *device-free:* $\hat D_{t+1} = [\hat{\mathbf p}_{t+1|t} + d_T\hat{\mathbf u}_{t+1};\ h_T]$;
- *terminal:* the predicted terminal position at $h_T$.

## Modeling decisions not specified in the paper

| Topic | Decision |
|---|---|
| Photodiode placement | Centers of a 3×3 grid (0.83, 2.5, 4.17 m); the central one at (2.6, 2.5), next to the luminaire. The corner ones are tilted toward the corner. |
| Discretization | 5 cm floor and wall elements; $\Delta P$ table every 5 cm for the standing and fallen body, with bilinear interpolation. Fall frames are computed with the full physics. |
| Photodiode noise | Shot + thermal with T = 290 K and R_L = 50 Ω (those of the IR receiver). Negligible compared with the change produced by the body. |
| Occupant vs. calibration | The occupant has the same dimensions and reflectances as the body used to calibrate the fingerprints. This is the optimistic case: the localization error is only that of the MLP. |
| CNN–GRU learning target | Displacement of the true position of whatever the source tracks (terminal or body), as in `monitoreo_aal/`. |
| IR reports | Exact terminal position when a report arrives; with no report, the last one is held. |
| Immobility rule with IR | The count resets if any report is missing within its 1.5 s window. |
| Err. 1 s | Error of the 1 s prediction relative to the source's true position, on the normal test episodes. With IR, only predictions made with a window of fresh reports. |
| Terminal elevation | Drawn at each interval, as in `wearable-comparison/`. |

## Limitations

- The routine, events and sensing are synthetic. The fall is kinematic: a cylinder dropping from 1.6 to 0.35 m. As a result, with the occupant on the floor the shadow nearly disappears and the estimate jumps.
- The occupant is identical to the calibration body and the noise is negligible, so the localization error is optimistic. With clothing or a body size different from the calibration, the error rises to several centimeters.
- Channel uses the assumptions of `ris_vlc.py`: first-order specular reflection, no mirror-to-mirror shadowing and no blockage of the reflected path.
- A single training seed per model.
