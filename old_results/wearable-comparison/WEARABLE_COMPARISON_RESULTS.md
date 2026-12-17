# Wearable with IR uplink vs. shadow sensing — results

Test episodes per set: 40. Same trajectories and protocol as `monitoreo_aal.ipynb`. Parameters and sources: README_WEARABLE_COMPARISON.md.

## IR uplink

- No report under normal motion: 55.0% of the time; mean outage 3.0 s, longest 15.3 s.
- Median SNR when a report is received: 24.2 dB (threshold 8.5 dB).
- After a fall: 59.7% without a report.
- Residual suspended for lack of fresh reports: 74.1% of normal time.

## Alert (wearable always worn)

| Detector | False alarms/h | Fall | Prolonged stop | Wandering | Slow gait |
|---|---|---|---|---|---|
| Shadow + CNN–GRU residual (paper) | 2.0 | 92% (1.8 s) | 78% (1.5 s) | 85% (2.8 s) | 0% (—) |
| Shadow + immobility rule | 0.0 | 90% (4.8 s) | 100% (4.3 s) | 0% (—) | 0% (—) |
| Wearable + CNN–GRU residual, outages not discarded | 1.0 | 0% (—) | 0% (—) | 2% (9.3 s) | 0% (—) |
| Wearable + CNN–GRU residual, suspended during outages | 0.7 | 25% (2.0 s) | 32% (1.6 s) | 42% (3.3 s) | 0% (—) |
| Wearable + height rule | 0.0 | 82% (1.2 s) | 0% (—) | 0% (—) | 0% (—) |
| Wearable combined (residual or height) | 0.7 | 82% (1.2 s) | 32% (1.6 s) | 42% (3.3 s) | 0% (—) |

Median delay in parentheses. Detection within 10 s.

## Detection vs. time without the wearable (combined wearable vs. shadow)

| Without wearable | Fall | Prolonged stop | Wandering |
|---|---|---|---|
| 0% | 82% vs 92% | 32% vs 78% | 42% vs 85% |
| 10% | 74% vs 92% | 29% vs 78% | 38% vs 85% |
| 20% | 66% vs 92% | 26% vs 78% | 34% vs 85% |
| 30% | 58% vs 92% | 23% vs 78% | 30% vs 85% |
| 50% | 41% vs 92% | 16% vs 78% | 21% vs 85% |
