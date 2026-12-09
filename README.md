# ECI frontier gap

Estimating the capability gap between American and Chinese AI labs over time using Epoch's public ECI and Anthropic's disclosed internal AECI.

## Results (December 9, 2026)

| Frontier comparison | ECI-point gap | Equivalent months at 16.6 points/year |
|---|---:|---:|
| US public − China public | 11.95 | 8.64 |
| US augmented − China public | 18.48 | 13.36 |

The top public US and Chinese scores are 172.87 and 160.92. The November internal Anthropic model (186.3 AECI) projects to 179.40 ECI. The main regression uses 24 same-name model matches: ECI = 18.38346 + 0.864261 × AECI (R² = 0.99245).

![Point gaps](results/gap.png)

![Equivalent months](results/months.png)

## Reproduce

Clone the repository and run:

```sh
python -m pip install numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3
python reproduce.py
```

The checked-in `epoch.csv` is a frozen six-column snapshot extracted from Epoch's official benchmark archive on December 9, 2026 (264 score rows); `anthropic_figure_2.csv` contains the supplied Figure 2 extraction. `results/source.json` records the source URL and archive SHA-256. No benchmark refitting is required. The script writes matches, exclusions, regression coefficients, internal projections, daily frontier data and charts to `out/`.

To download a fresh official archive instead, run `python reproduce.py --epoch https://epoch.ai/data/benchmark_data.zip`. Epoch revises its historical index as new data arrive; a release-date cutoff alone cannot recover an earlier calibration.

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

## Data coverage and validation

The official Epoch archive was downloaded and processed successfully by [GitHub Actions](https://github.com/realwadezhou/eci-frontier-gap/actions/runs/48415940796). The frozen inputs and generated results were committed in `063685d`. The 264 source rows include 21 with unknown accessibility and two marked unreleased; they are retained in the snapshot and excluded from public frontiers. Records with missing country or uncertain access are listed in `results/metadata_exclusions.csv`. None of the unknown-access or missing-country records could raise the relevant public frontier over the plotted period (January 2025–December 9, 2026), even under favorable group assignments. Seven AECI observations were not matched to released ECI model records (including the different Fable 5.1 checkpoint); the reasons are in `results/unmatched.csv`. Calibration matches are in `results/matches.csv`.

All point estimates are conditional on the model coverage and identifying assumptions above. The growth-rate conversion is an equivalent amount of historical frontier progress, not an estimate of how long China will take to catch up. The actual elapsed-calendar lag is reported separately in `results/latest.csv` and is not the same as equivalent months.
