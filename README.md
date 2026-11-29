# Wearable with IR uplink vs. shadow sensing

`wearable_comparison.py` asks what is lost by avoiding wearables. It compares two ways of giving the edge controller the occupant's position:

| | A) Wearable + IR uplink | B) Shadow sensing (paper) |
|---|---|---|
| Device on the occupant | LiFi user device | None |
| What reaches the controller | Occupant (x, y) and device height, over an infrared uplink | Occupant (x, y), estimated by the infrastructure |
| Position error | 5 cm (scenario table) | 5 cm (scenario table) |
| When it is unavailable | Uplink blocked or outside the receiver field of view; device not worn or not charged | Assumed always available |

The scenario (room, luminaire, occupant, body blocker, routine, events), the CNN–GRU predictor (`cnn_gru_aal.pt`), the seeds and the alert protocol are those of `monitoreo_aal.ipynb`, reused without changes. Every new parameter comes from a published reference.

## How to run

From this folder, with the requirements of the notebook (`numpy`, `matplotlib`, `torch`):

```bash
python wearable_comparison.py                 # full run, ~8 min on CPU
python wearable_comparison.py --quick         # 10 episodes per test set, to check that it runs
python wearable_comparison.py --retrain-stale # variant: model trained on stale reports (+~10 min)
```

| Output | Content |
|---|---|
| `wearable_comparison_results.json` | All numbers and the parameters used |
| `WEARABLE_COMPARISON_RESULTS.md` | Tables generated from the JSON |
| `figuras/wearable_comparison.{pdf,png}` | Detection vs. time without the wearable |

## Parameters and sources

| Parameter | Value | Source |
|---|---|---|
| IR LED optical power | 440 mW | [C19], Table I (LED maximum optical power) |
| IR LED half-power semi-angle | 60° | [C19], Table III |
| Receiver field of view | 50° | [C19], Table III |
| Concentrator refractive index | 1.5 | [C19], Table III |
| Photodiode area | 7.1 mm² | [C19], Table I |
| APD gain | 10 | [C19], Table I |
| Photodiode responsivity (infrared) | 0.4 A/W | [C20], Table I |
| Receiver position and orientation | At the AP, height 3 m, facing down | [C19]; the AP is the scenario luminaire at (2.5, 2.5, 3.0) m |
| Noise | Thermal, 4k_BT/R_L over the bandwidth, T = 290 K, R_L = 50 Ω | [C19], Table III |
| Bandwidth | 100 MHz | [C19], fixed-bandwidth case |
| Target BER | 3.8 × 10⁻³ | [C19], Table I |
| SNR threshold | 8.5 dB, from BER = Q(√SNR) for OOK | [KN04] |
| Device height, standing | 1.25 m | [C19], Table III |
| Device-to-user distance | 0.3 m, device facing the user | [C19], Table III and system model |
| Device elevation angle, standing | Laplace, mean 29.78°, std 7.87° | [C19] |
| Height rule threshold | 0.75 m, the sitting device height | [C19], Table III |
| Height rule duration | 1 s, the score window W | Paper scenario table |
| Position error | 5 cm | Paper scenario table |
| Body blocker | Cylinder, r = 0.15 m, h = 1.6 m | Paper scenario table ([C19] uses h = 1.7 m) |

**Not a parameter:** the fraction of time without the wearable is swept from 0 to 50%. No published wear-time figure was found. Fleming and Brayne [FB08] report that call alarms were widely available but not used in most falls that led to a long lie.

## Model

### IR uplink

The device transmits from its front face toward the receiver of the LiFi access point. The channel uses the same Lambertian line-of-sight gain, concentrator and body-blockage model as `ris_vlc.py`, with the parameters above. The APD gain multiplies the photocurrent, so it enters as R·G.

A report is received when the SNR reaches the threshold. Otherwise the controller keeps the last report. During and after a fall, the device follows the terminal fall model of the paper code (`sim_aal.py`).

### Alert

- **Wearable residual:** the CNN–GRU residual on the reported positions. It is suspended until the samples the score uses (L + H + W = 3 s) are all fresh reports, because held reports followed by a jump look like anomalies. The unmasked version is also reported, to show this effect.
- **Height rule:** an alert when the reported device height stays below the sitting device height for one score window. Only the wearable allows it.
- **Combined wearable detector:** an alert when either the residual or the height rule exceeds its threshold.
- **Thresholds:** calibrated on the same hour of normal motion as in the paper.
- **Wearable absence:** a fraction p of the time without the wearable gives no reports, so detection scales by (1 − p).

### Why the wearable uses the paper model

With fresh reports, the device delivers the occupant's position with the same 5 cm error as shadow sensing, so a model trained only on fresh reports is the paper model. Training instead on the reports held during outages (`--retrain-stale`) teaches the model that abrupt stops are normal, because an outage looks like one.

## Results (40 test episodes per set)

| Detection within 10 s | False alarms/h | Fall | Prolonged stop | Wandering |
|---|---|---|---|---|
| Shadow + CNN–GRU (paper) | 2.0 | 92% | 78% | 85% |
| Wearable combined, always worn | 0.7 | 82% | 32% | 42% |
| Wearable combined, worn 90% of the time | 0.7 | 74% | 29% | 38% |
| Wearable combined, worn 70% of the time | 0.7 | 58% | 23% | 30% |

Slow gait is not detected by any method within the 1 s window.

With a single access-point receiver, a 50° field of view and a device that faces its user, the IR uplink delivered no report 55% of the time under normal motion. Outages lasted 3.0 s on average and 15.3 s at most. When a report was received, its median SNR was 24.2 dB, so the outages come from blockage and geometry, not from the power budget.

The residual was therefore suspended 74% of the time. The wearable caught most falls through its height, but missed most prolonged stops and wandering episodes, even when always worn.

**Conclusion.** With link parameters taken from the IR LiFi uplink literature, shadow sensing detected more events of every type than a wearable that reports its position over an IR uplink, even with the wearable always worn and charged. The gap widens with the time the wearable is not worn.

## Limitations

- **Single receiver:** the uplink uses a single receiver at the access point, as in [C19]. Several receivers or angle-diversity receivers would reduce the outages, but the references do not give values for that layout.
- **Elevation angle:** it is drawn independently at each 100 ms interval from the standing distribution of [C19], which was measured for static users.
- **Sensing:** neither the shadow-sensing mechanism nor the device's self-positioning is simulated. Both are represented as the true position plus 5 cm of noise.
- **Downlink:** the downlink is not compared. The wearable of [C19] (1.25 m, 0.3 m) and the terminal of the paper scenario (0.85 m, 0.2 m) are different devices, and comparing them would need values that the references do not give.

## References

- [C19] C. Chen, D. A. Basnayaka, A. A. Purwita, X. Wu, and H. Haas, "Physical layer performance evaluation of wireless infrared-based LiFi uplink," arXiv:1904.13163, 2019. Extended as "Wireless infrared-based LiFi uplink transmission with link blockage and random device orientation," *IEEE Trans. Commun.*, vol. 69, no. 2, pp. 1175–1188, 2021.
- [C20] C. Chen, S. Fu, X. Jian, M. Liu, X. Deng, and Z. Ding, "NOMA for energy-efficient LiFi-enabled bidirectional IoT communication," arXiv:2005.10104, 2020.
- [KN04] T. Komine and M. Nakagawa, "Fundamental analysis for visible-light communication system using LED lights," *IEEE Trans. Consum. Electron.*, vol. 50, no. 1, pp. 100–107, 2004.
- [FB08] J. Fleming and C. Brayne, "Inability to get up after falling, subsequent time on floor, and summoning help: prospective cohort study in people over 90," *BMJ*, vol. 337, a2227, 2008.