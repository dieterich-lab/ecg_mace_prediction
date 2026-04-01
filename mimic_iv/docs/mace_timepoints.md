# MACE Timepoints and Prediction Horizons

## Why multiple timepoints

The project evaluates short-, medium-, and long-horizon risk prediction from ECGs.

- 30-day horizon: near-term risk
- 90-day horizon: intermediate risk
- 365-day horizon: 1-year risk
- 730-day horizon: 2-year risk
- 1095-day horizon: 3-year risk

## Event anchoring rules

For each ECG timestamp, `days_to_mace` is computed to the **nearest future** event anchor from the subject's event list.

Anchor selection by event type:

- `CV_Death` -> `deathtime` (CV-death cohort)
- `AllCause_Death` -> `deathtime` (all-cause cohort)
- `AMI` and `Stroke` -> `admittime`

If a subject has multiple event types or multiple admissions, all anchors are considered and the nearest future anchor is used.

## Label definition for a given horizon H (days)

Given ECG time $t_{ecg}$ and nearest future anchor time $t_{event}$:

$$
\Delta = \frac{t_{event} - t_{ecg}}{\text{1 day}}
$$

Labeling logic:

1. If no future anchor exists, exclude ECG
2. If exclusion window is enabled and $\Delta$ is inside that pre-event window, exclude ECG
3. If $\Delta \le H$, label positive (1)
4. Else, label negative (0)

## Recommended sensitivity-analysis framing

When writing results, treat horizon as independent axes:

- Horizon axis: 30 vs 90 vs 365 days
