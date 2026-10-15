# Explainability: why Integrated Gradients was rejected for the ECG-FM

Manuscript-ready methods subsection. Generated 2026-09-24.
Related code: `mimic_iv/src/mace_prediction/integrated_gradients_ecg.py` (retained
as negative evidence), `occlusion_saliency_ecg.py` (method used).

---

## 1. Text for the manuscript

> **Explainability of the ECG foundation model.**
> Saliency for the ECG backbone was computed with **occlusion (ablation)
> analysis**: the importance of a lead, or of a lead × time-window segment, is the
> drop in predicted 1-year MACE risk when that segment is replaced by a zero-mV
> baseline,
> $I(s) = p(x) - p(x \, \text{with } s \text{ occluded})$.
> Two hundred patients per cohort were sampled stratified by decile of predicted
> risk (50 per quartile), and each was probed over 12 leads and 12 × 25
> time-windows. As an internal validity check, occluding every segment must
> reproduce the baseline prediction; the maximum absolute discrepancy was
> **0.0** in both cohorts.
>
> Integrated Gradients [Sundararajan et al., 2017] was evaluated first and
> **rejected as inapplicable to this architecture**. The classifier head
> mean-pools using an integer count of non-zero positions,
> $z = \sum_t x_t \,/\, \#\{t : x_t \neq 0\}$, which is piecewise constant in the
> input; the logit is therefore a step function along the IG interpolation path.
> Measured over 200 interpolation points from baseline to input,
> the median absolute increment was $3\times10^{-6}$ while the maximum was 0.342,
> with $\sum|\Delta F| = 0.4936$ against a total change of
> $|F(x)-F(x')| = 0.4909$: the derivative is essentially zero everywhere and the
> entire change is delivered in discrete jumps. Consequently the completeness
> axiom $\sum_i \mathrm{IG}_i = F(x) - F(x')$ failed and its error **diverged with
> discretisation** rather than converging (Table 1), and $\sum_i \mathrm{IG}_i
> \approx -0.018$ while the logit moved $0.49$. The autograd gradient itself was
> verified correct against central finite differences (directional derivative
> 1.464033 vs 1.463890 at $h=10^{-4}$), confirming that the failure is a property
> of the model rather than of the implementation. Gradient-based saliency is
> therefore not reported for this model; occlusion analysis requires no
> differentiability and is unaffected.

**Table 1 — Integrated Gradients completeness-axiom error vs discretisation.**
Relative error $\max_i |\sum_j \mathrm{IG}_j - (F(x_i) - F(x'_i))| / |F(x_i) - F(x'_i)|$.

| Riemann steps | Completeness max relative error |
|---|---|
| 8 | 1.48 |
| 32 | 9.25 |
| 64 | **13.31** |
| 128 | 11.33 |

The error increases with refinement, which is the signature of an integrand that
is zero almost everywhere — not of an under-resolved integral.

---

## 2. Engineering detail (for reproducibility, not for the manuscript)

### 2.1 Two fairseq autograd gates must be opened for *any* input-gradient method

| # | Location | Behaviour | Fix |
|---|---|---|---|
| 1 | `ECGTransformerModel.forward` — `ft = freeze_finetune_updates (5568) <= num_updates (0)` → `False` | the **entire encoder** runs inside `torch.no_grad()` | `model.num_updates = model.freeze_finetune_updates` |
| 2 | `get_embeddings` — `feature_grad_mult = 0.1` | `GradMultiply` scales the input gradient by **10×** | `encoder.feature_grad_mult = 1.0` |

Also note: **do not** freeze the parameters with `requires_grad_(False)`. That alone
makes the output lose its `grad_fn` and silently yields an all-zero saliency map.

Both edits leave the forward values unchanged, which the script asserts explicitly
(`enable_input_grad()` then a bit-identical logit comparison) so that the
attributed function is provably the same one that produces the reported metrics.

### 2.2 Diagnosing the failure

| Check | Result | Conclusion |
|---|---|---|
| `out.requires_grad` after opening gates | `True`; grad_fn present | graph exists |
| Autograd vs central finite difference | 1.464033 vs 1.463890 | **gradient is correct** |
| Logit batch-invariance | differences ~1e-6 | not a batching artefact |
| `sum(IG)` vs `F(x) − F(x')` | −0.018 vs −0.4909 | attribution is meaningless |
| Increments along the path | median 3e-6, max 0.342, Σ\|ΔF\| ≈ total | **logit is piecewise constant** |

### 2.3 Root cause

`fairseq_signals/models/classification/ecg_transformer_classifier.py`:

```python
x = self.final_dropout(x)
if padding_mask is not None and padding_mask.any():
    x[padding_mask] = 0
x = torch.div(x.sum(dim=1), (x != 0).sum(dim=1))   # integer count -> step function
x = self.proj(x)
```

The denominator `(x != 0).sum(dim=1)` is an integer count of non-zero positions, so
it changes discretely whenever the exact-zero pattern of the features changes — and
`x[padding_mask] = 0` injects exact zeros by construction. The composed logit is
therefore piecewise constant with jumps.

**Implication:** this is not an IG-specific problem. Gradient × input, SmoothGrad,
and any other `∂y/∂x`-based method inherit the same defect for this checkpoint.

---

## 3. Alternative gradients that were considered

| Option | Verdict |
|---|---|
| Gradient × input, SmoothGrad | rejected — same `∂y/∂x` defect |
| IG on the embedding rather than the logit | rejected — the step function is in the head; the embedding is 768-d and not clinically interpretable |
| Replace the head pooling with a differentiable mean, retrain, then IG | possible but changes the model, invalidating every reported metric |
| **Occlusion / ablation** | **adopted** — no differentiability required, clinically interpretable, has an exact validity check |

A caveat to state: occlusion importances are **not additive** (they measure local
necessity, not a decomposition), and they are sensitive to the choice of baseline.
The zero-mV flatline was used, which corresponds to an isoelectric ECG.

---

## 4. Artefacts

```
outputs/occlusion_saliency/
  occlusion_lead_bar_{mimic,heedb}.png      per-lead Δp, mean ± 95% CI
  occlusion_heatmap_{mimic,heedb}.png       12 leads × 25 time-windows
  occlusion_by_quartile_{mimic,heedb}.png   heat-map per predicted-risk quartile
  occlusion_example_{mimic,heedb}.png       highest-risk patient, all 12 leads
  occlusion_{mimic,heedb}.npz               raw arrays (lead_imp, win_imp, probs, quartiles)
  occlusion_summary_{mimic,heedb}.json      lead ranking + validity check
```

Job **704087**, 4 min on one Hopper GPU. Validity check `max |Δp| = 0.0` for both
cohorts.

### Significant leads (one-sample t-test vs 0, n = 200 per cohort)

`dP = p(x) − p(x with the lead occluded)`; `dP > 0` = the lead **supports** the
prediction, `dP < 0` = it acts **against** it.

| Cohort | n sig. | Supports (dP > 0) | Opposes (dP < 0) |
|---|---|---|---|
| MIMIC | 5 / 12 | V2 (+0.0087), V1 (+0.0061), III (+0.0016) | II (−0.0057), aVR (−0.0040) |
| HEEDB | 8 / 12 | V6 (+0.0044), V1 (+0.0042), V5 (+0.0028) | II (−0.0085), aVR (−0.0054), aVF (−0.0032), aVL (−0.0012), III (−0.0009) |

**What replicates across cohorts:**
* **V1 supports** the prediction in both (p = 9.3e-05 MIMIC, 3.1e-03 HEEDB) — the
  only lead to do so consistently.
* **II and aVR oppose** in both, and carry the strongest effects of any lead
  (II: p = 1.6e-08 / 3.5e-19; aVR: p = 1.4e-06 / 4.3e-11).

**What does not replicate:** V2 is the top supporting lead in MIMIC but is not
significant in HEEDB (p = 0.12); conversely V5/V6 support only in HEEDB. So the
honest statement is that the model relies on **V1 for positive evidence and on
II/aVR with opposite polarity**, with the remaining precordial leads
cohort-dependent — not a blanket "precordial dominance".

Full table: `outputs/occlusion_saliency/lead_significance.{csv,json}`
(`mimic_iv/src/mace_prediction/analyze_occlusion_significance.py`).

---

## 5. Saliency drawn directly on the ECG (attention + occlusion)

`outputs/ecg_saliency/` — job **704864** (1 min, gpu-g4-1).
`mimic_iv/src/mace_prediction/ecg_saliency_overlay.py`,
`slurm_scripts/mace_prediction/run_ecg_saliency_overlay.sh`.

For one high-confidence **positive** case and one low-risk **negative** control, the
12-lead 5-second ECG is drawn with the attention **overlaid directly on the
waveform**:

| Element | Source | Claim |
|---|---|---|
| **red heat-map behind the trace** | the model's own **self-attention** | *where in time the model looks* — correlational |
| **black waveform on top** | the ECG itself | never obscured — drawn last, at higher z-order |
| **thin strip beneath** | **occlusion** Δp per lead × 100 ms window | *which lead at which time it needs* — causal |

Presenting both is deliberate: they are different claims and they need not agree.

> **Rendering note.** The attention image must be drawn BEFORE the trace and the axes
> limits set AFTER it. `Axes.imshow()` resets the view limits to its `extent`, so a
> ribbon drawn last silently clips the ECG — an earlier version pinned y to the
> ribbon band and every patient looked identical. `draw_panel()` now enforces the
> order and sets the limits explicitly.

### Attention extraction (model-native)

The architecture has a first-class switch for this — `saliency: bool` in
`TransformerModelConfig`, which sets `self.need_weights` in the `TransformerEncoder`
(`"whether to extract self-attention weights"`). It must be enabled on the encoder
**and all 12 layers**, otherwise the layer returns `None` and the encoder raises
`TypeError: expected Tensor ... but got NoneType`:

```python
for mod in model.modules():
    if hasattr(mod, "need_weights"):
        mod.need_weights = True
```

Attention shape is `(batch, 12 layers, 156 tokens, 156 tokens)`; 156 tokens over
2500 samples is **32 ms per token**. Because the classifier **mean-pools over
tokens** (there is no CLS token), relevance is computed with an **attention rollout**
(Abnar & Zuidema 2020; residual treated as identity, row-normalised, multiplied
across layers) and then averaged over the query axis — each key token's average use
by all queries.

**Caveat that must appear in the manuscript:** attention weights are *not* a causal
explanation (Jain & Wallace 2019; Serrano & Smith 2019). They are reported as an
auxiliary view, and the occlusion maps carry the causal claim. The rollout relevance
was also checked for the usual edge artefact of rollout without a CLS token and is
**not** edge-dominated (edge/middle ratio 0.2–0.8; the middle is higher).

### Figures

| File | Content |
|---|---|
| `saliency_overlay_positive_{cohort}.png` | high-risk case (MIMIC p=0.994, HEEDB p=0.946), all 12 leads |
| `saliency_overlay_negative_{cohort}.png` | low-risk control (MIMIC p=6.4e-05), all 12 leads |
| `saliency_compare_{cohort}.png` | case vs control on the top-3 leads side by side |
| `attention_ecg_{cohort}.png` | attention over lead II for 6 patients spanning the risk range |
| `ecg_saliency_{cohort}.{npz,json}` | raw attention + occlusion arrays, case/control ids |

Top-3 leads by occlusion in the plotted cases: MIMIC V3, V6, V5 · HEEDB V3, V1, V2.
All figures `dpi=300`. Job 704958.

In the MIMIC high-risk case the attention concentrates in a **single dark band in V2
just before 4 s**, at the same time as a visible signal artefact in that trace — i.e.
the model is keying on a specific, inspectable waveform event rather than a
whole-record average.
