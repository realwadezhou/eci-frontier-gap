# ECI frontier gap

How far ahead of China is the US in AI capability? This project compares the two frontiers using Epoch's public ECI, then adds the internal models Anthropic has disclosed on its own index (AECI), converted to the ECI scale.

![US–China gap in ECI points](results/gap.png)

| Comparison | ECI gap | Equivalent months (16.6 ECI/year) |
|---|---:|---:|
| US public − China public | 11.95 | 8.64 |
| US including internal models − China public | 18.49 | 13.37 |

Epoch snapshot: December 9, 2026. Internal-model update: December 10, 2026 reporting. The second row is a projection and rests on the [assumptions below](#method-and-assumptions).

## The gap in months

The same gap, divided by Epoch's reasoning-era trend of 16.6 ECI points a year. This is a unit conversion, not a forecast of when China catches up.

![US–China gap in equivalent months](results/months.png)

## The frontiers

The best public models score 172.87 (US) and 160.92 (China). The latest disclosed internal Anthropic model, **Model 7**, projects to 179.41.

![US and Chinese frontiers](results/frontiers.png)

## Calibration: from AECI to ECI

Internal models have no ECI score, so we estimate one from 24 released models scored on both indexes: ECI = 18.38346 + 0.864261 × AECI (R² = 0.99245).

![AECI to ECI calibration](results/calibration.png)

| Internal observation | Date available | AECI | Projected ECI |
|---|---|---:|---:|
| August internal | Aug 2026 | 175.8 | 170.32 |
| September internal (consistent with Model 4) | Sep 2026 | 181.8 | 175.51 |
| Model 5 | 2026-10-21 | 179.99 | 173.94 |
| Model 6 | 2026-11-06 | 183.59 | 177.05 |
| Model 7 | 2026-11-10 | 186.32 | 179.41 |

**Sensitivity:** the relationship is flatter among recent models, and Model 7 lies beyond the AECI range of the released ones. Fitting only models with AECI of at least 150 (dashed line, n = 15) puts Model 7 at 177.38, which lowers the gap including internal models from 18.49 to 16.46 points (11.90 months).

Model 5 does not advance the running frontier. Model 7 supersedes the rounded November observation (186.3 AECI) in the earlier chart. Exact dates and two-decimal scores for Models 5–7 are transcribed from the supplied screenshot of reporting accompanying Figure 1; see provenance below.

## Reproduce

```sh
python -m pip install numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3
python reproduce.py
```

Inputs: `epoch.csv` (264 published general ECI records, frozen December 9), `anthropic_figure_2.csv` (unchanged December 4 chart extraction), and `anthropic_internal_updates.csv` (three additional/refined observations). The script writes matches, exclusions, regression coefficients, internal projections, daily frontiers and charts to `out/`. No benchmark refitting is required.

Use `python reproduce.py --epoch https://epoch.ai/data/benchmark_data.zip --as-of YYYY-MM-DD` to analyze a fresh archive. Epoch revises historical scores; a cutoff alone cannot reconstruct an earlier calibration. The frozen archive URL and SHA-256 are in [results/source.json](results/source.json).

## Primary sources

### Capability data and methods

| Source | What we use |
|---|---|
| Epoch AI — [ECI](https://epoch.ai/eci), [official data ZIP](https://epoch.ai/data/benchmark_data.zip), [estimation code](https://github.com/epoch-research/eci-public) | General ECI scores, public release dates, country and accessibility metadata |
| Epoch AI — [Updating the ECI methodology to use a Bayesian model](https://epoch.ai/publications/eci-bayesian-methodology), 2026-11-04 | Reasoning-era trend of 16.6 ECI/year (90% interval: 14.6–18.7) |
| Anthropic — Jared Kaplan, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier), 2026-12-04, Figure 2 | AECI calibration pairs and original internal observations |
| Anthropic Institute — [Recursive Self-Improvement and the Pace of AI Progress](https://www.anthropic.com/research/working-papers/2026-04), reported 2026-12-10, Figure 1 | Internal model numbering and finer-grained timeline; figure note specifies the Dec 4 AECI vintage |

**Provenance of the update:** The December 10 working-paper link could not be reopened during this update. The supplied screenshot shows Figure 1, “The AECI Frontier,” and accompanying text by @scaling01 listing exact Model 5–7 dates and scores. The plotted labels and approximate scores are visible in the figure; the exact numerical transcription has not been independently checked against the paper's underlying data. No third-party benchmark estimates are used. The earlier released-model calibration is unchanged. August and September retain the original month-level labels and month-end placement; the September point is consistent with Model 4 in the new figure.

### Anti-distillation timeline (primary lab disclosures)

| Chart marker | Source |
|---|---|
| 2025-09-04 — expanded regional sales restrictions | Anthropic, [Updating restrictions of sales to unsupported regions](https://www.anthropic.com/news/updating-restrictions-of-sales-to-unsupported-regions) |
| 2026-02-23 — public campaign disclosure | Anthropic, [Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) |
| 2026-07-28 — disruption of campaign partly attributed to Moonshot-linked individuals (reported Sep 30) | OpenAI, [Disrupting a coordinated model-distillation campaign](https://openai.com/index/disrupting-a-coordinated-model-distillation-campaign/) |
| 2026-10-12 — reports reduced reasoning extraction | Anthropic, [Strengthening our defenses against distillation attacks](https://www.anthropic.com/news/distillation-defenses) |
| 2026-11-20 — reports improved safeguards and enforcement | OpenAI, [Combatting adversarial distillation](https://openai.com/index/combatting-adversarial-distillation/) |

## Method and assumptions

- Fit ordinary least squares on same-lab, same-name released models; normalize punctuation and the Claude prefix. Exclude ambiguous/missing matches and Fable 5.1 (different internal checkpoint). Report Anthropic-only and recent-model fits as sensitivity checks. Claude is evaluated at best internal settings, OpenAI at public settings, so even name matches need not be like-for-like.
- Public frontiers are running maxima by public release date and developer country; compare global open/closed weights separately. The US frontier including internal models (`us_augmented` in the output files) adds projected disclosed internal-only models on internal availability dates (month-end for month-only observations). No extrapolation beyond the latest observation or backdating of subsequently released models.
- Equivalent months = gap × 12 / 16.6. The output also reports calendar lag since the corresponding leading frontier first reached the trailing frontier's current score minus one point. Neither measure predicts catch-up time.

**Identifying assumption:** disclosed American internal models adequately represent the actual US internal frontier, and Chinese firms have no stronger internal-only models than their observed public frontier. These are assumptions, not findings. Undisclosed stronger Chinese models reduce the actual gap; undisclosed stronger US models increase it, all else equal. Anthropic reports no AECI for OpenAI's unreleased model. Cross-index extrapolation and unequal inference settings create further uncertainty.

Enforcement markers are descriptive, not causal estimates. Disclosure dates may postdate actual restrictions; development lags, compute access and AI-assisted R&D are confounders.

## Closed vs. open weights

The gap between the best closed and best open-weight models worldwide is usually identical to the public US–China gap, because China's best model is usually also the best open-weight one. They diverged briefly in 2026 (March 31 – April 6 and May 19 – July 15), when China's best model was a closed Qwen model. See the [closed–open chart](results/closed_open.png).

## Audit

The [original official-data run](https://github.com/realwadezhou/eci-frontier-gap/actions/runs/48415940796) froze Epoch's six-column snapshot in commit `063685d`. Of the 264 scores, 21 have unknown access and two are marked unreleased; these do not enter public frontiers. Missing or uncertain metadata cannot change the public frontiers during the plotted period under favorable group assignments. See [metadata exclusions](results/metadata_exclusions.csv), [matches](results/matches.csv), [unmatched](results/unmatched.csv), [regression fits](results/fits.csv), [internal estimates](results/internal.csv) and [latest results](results/latest.csv). The original calibration excludes seven released-model observations.
