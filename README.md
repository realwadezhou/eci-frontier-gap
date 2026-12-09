# ECI frontier gap

Estimating the capability gap between American and Chinese AI labs over time using Epoch's public ECI and Anthropic's disclosed internal AECI.

## Reproduce

1. Download **ECI model scores** (general ECI) from [Epoch's Downloads section](https://epoch.ai/eci#downloads). Save it as `epoch.csv`.
2. Run:

```sh
python -m pip install numpy pandas matplotlib
python reproduce.py --epoch epoch.csv
```

The three source files are this README, the original Figure 2 extraction (`anthropic_figure_2.csv`), and `reproduce.py`. The script saves the normalized score snapshot, model matches and exclusions, regression coefficients, internal projections, daily frontier series and two charts in `out/`. For exact reruns, retain `out/epoch_used.csv` and pass it to `--epoch`. No underlying benchmark evaluations or model refitting are needed.

The default cutoff is December 9, 2026. Epoch revises its entire historical index as new data arrive; a release-date cutoff alone cannot recover an earlier calibration.

## Method

- Match same-lab, same-name released models across the two indices after normalizing punctuation and the Claude prefix. Ambiguous or absent matches are excluded; Fable 5.1 is excluded because Anthropic identifies a different internal checkpoint. Audit `out/matches.csv` and `out/unmatched.csv`. Name matches do not guarantee identical inference settings.
- Fit ECI = intercept + slope × AECI by ordinary least squares. Project the three internal-only Anthropic models; report sensitivity to Anthropic-only and recent-model fits (AECI ≥ 150).
- A public frontier is the running maximum ECI among models in the relevant group, dated by public release. Compare US versus China and global closed versus open weights separately.
- The augmented US frontier is the running maximum of the US public frontier and the three disclosed internal-only projections, dated at the end of their reported months. This does not backdate subsequently released models to their internal release dates, and does not extrapolate beyond the latest internal observation. Before those disclosures the two US series coincide by construction.
- Equivalent months = ECI gap × 12 / 16.6, using Epoch's reasoning-era growth estimate. The output also gives elapsed months since each US series first reached the current Chinese score (with a one-point tolerance). These are not forecasts of catch-up time.

## Identifying assumption

**We assume that the latest disclosed American internal models adequately represent the actual US internal frontier and that Chinese firms do not have stronger internal-only models than their observed public frontier.**

These are assumptions, not findings. A stronger undisclosed Chinese model would reduce the actual bilateral gap; a stronger undisclosed US model would increase it, all else equal. Anthropic expressly reports no AECI for the unreleased OpenAI model in Figure 1. The augmented series is consequently a conditional proxy, not a measurement of both countries' true internal frontiers. Cross-index extrapolation and differences in evaluation settings create additional uncertainty.

## Enforcement timeline

Dates are descriptive annotations, not causal estimates. Public disclosures may postdate actual enforcement. Training and release delays, compute restrictions, and changes in R&D productivity complicate attribution.

| Date | Event |
|---|---|
| 2025-09-04 | [Anthropic expands regional sales restrictions](https://www.anthropic.com/news/updating-restrictions-of-sales-to-unsupported-regions) |
| 2026-02-23 | [Anthropic reports distillation campaigns](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) |
| 2026-07-28 | [OpenAI disrupts campaign attributed in part to Moonshot-linked individuals](https://openai.com/index/disrupting-a-coordinated-model-distillation-campaign/) (reported September 30) |
| 2026-10-12 | [Anthropic reports reduced reasoning extraction](https://www.anthropic.com/news/distillation-defenses) |
| 2026-11-20 | [OpenAI reports improved safeguards and increased enforcement](https://openai.com/index/combatting-adversarial-distillation/) |

## Sources

- Epoch AI, [Epoch Capabilities Index](https://epoch.ai/eci), published general model scores and metadata (CC BY); [official estimation code](https://github.com/epoch-research/eci-public). [November 4 Bayesian methodology update](https://epoch.ai/publications/eci-bayesian-methodology): 16.6 ECI/year in the reasoning era.
- Jared Kaplan, Anthropic, [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier), December 4, 2026, Figure 2. Included CSV is a supplied extraction of that chart, with month-level date precision. Claude models are evaluated at best internal settings; OpenAI models at public settings. Claude dates refer to internal release except Claude 2. The three internal-only AECI values are 175.8, 181.8, 186.3.

## Status

The official December 9 Epoch CSV could not be retrieved in the authoring environment. The supplied AECI observations are included; incomplete manually collected Epoch scores are deliberately omitted. The code has not yet been validated against the full official CSV. Inspect the generated matches and metadata before citing results. No frozen December 9 ECI snapshot or final numerical result is claimed yet.
