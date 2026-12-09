"""Reproduce the ECI frontier comparison from first-party score data."""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--epoch", required=True, type=Path,
               help="Published ECI model scores CSV from epoch.ai/eci#downloads")
p.add_argument("--as-of", default="2026-12-09")
p.add_argument("--start", default="2025-01-01")
p.add_argument("--rate", type=float, default=16.6)
args = p.parse_args()
out = ROOT / "out"
out.mkdir(exist_ok=True)
end = pd.Timestamp(args.as_of)
if args.rate <= 0:
    p.error("--rate must be positive")

def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def model_key(s):
    return key(re.sub(r"^claude\s+", "", str(s), flags=re.I))

def column(df, *names):
    for name in names:
        matches = [c for c in df.columns if key(c) == key(name)]
        if len(matches) == 1:
            return df[matches[0]]
    raise ValueError(f"Missing column {names}; available: {list(df.columns)}")

raw = pd.read_csv(args.epoch)
e = pd.DataFrame({
    "model": column(raw, "model", "display_name", "model_group", "model_name"),
    "organization": column(raw, "organization", "lab", "developer"),
    "country": column(raw, "country", "country_group"),
    "accessibility": column(raw, "accessibility", "weight_access", "weight_accessibility"),
    "release_date": pd.to_datetime(column(raw, "release_date", "date"), errors="coerce"),
    "eci": pd.to_numeric(column(raw, "general_eci", "eci", "eci_score", "general_eci_score"), errors="coerce"),
}).dropna(subset=["model", "release_date", "eci"])
e = e[e.release_date <= end].copy()
# Unreleased/private/preview-only records are not public frontier observations.
# Check the source metadata: a missing designation is not proof of public release.
e = e[~e.accessibility.fillna("").str.contains(r"internal|unreleased|private|preview.only", case=False)]
e.to_csv(out / "epoch_used.csv", index=False)
a = pd.read_csv(ROOT / "anthropic_figure_2.csv")
a["date"] = pd.to_datetime(a.date_month + "-01") + pd.offsets.MonthEnd(0)
a = a[a.date <= end].copy()
e["key"] = e.model.map(model_key)
e["lab"] = e.organization.map(key)
pairs, unmatched = [], []
for r in a[a.series != "internal models"].itertuples():
    candidates = e[(e.key == model_key(r.model)) & (e.lab == key(r.company))]
    # Earlier internal checkpoint explicitly identified in the Figure 2 caption.
    if r.model == "Fable 5.1":
        unmatched.append((r.company, r.model, "different checkpoint"))
        continue
    if len(candidates) != 1:
        unmatched.append((r.company, r.model, f"{len(candidates)} exact matches"))
        continue
    m = candidates.iloc[0]
    pairs.append((r.company, r.model, m.model, r.aeci, m.eci))
pairs = pd.DataFrame(pairs, columns=["company", "aeci_model", "epoch_model", "aeci", "eci"])
pairs.to_csv(out / "matches.csv", index=False)
pd.DataFrame(unmatched, columns=["company", "model", "reason"]).to_csv(out / "unmatched.csv", index=False)
if len(pairs) < 3:
    raise ValueError("Too few exact matches. Inspect matches/unmatched and source names.")

internal = a[a.series == "internal models"].copy()
fits = []
for name, sample in [
    ("all", pairs),
    ("anthropic", pairs[pairs.company == "Anthropic"]),
    ("recent", pairs[pairs.aeci >= 150]),
    ("recent_anthropic", pairs[(pairs.company == "Anthropic") & (pairs.aeci >= 150)]),
]:
    if len(sample) < 3 or sample.aeci.nunique() < 2:
        continue
    slope, intercept = np.polyfit(sample.aeci, sample.eci, 1)
    predicted = intercept + slope * sample.aeci
    rmse = np.sqrt(np.mean((sample.eci - predicted)**2))
    fits.append((name, len(sample), intercept, slope, rmse))
    internal[name] = intercept + slope * internal.aeci
    print(f"{name}: n={len(sample)}, ECI={intercept:.3f}+{slope:.4f}*AECI, RMSE={rmse:.2f}")
pd.DataFrame(fits, columns=["sample", "n", "intercept", "slope", "rmse"]).to_csv(out / "fits.csv", index=False)
internal.to_csv(out / "internal.csv", index=False)
print(internal[["model", "aeci", "all"]].to_string(index=False))

dates = pd.date_range(e.release_date.min().normalize(), end, freq="D")
country = e.country.map(key)
access = e.accessibility.fillna("").map(key)

def frontier(frame, date="release_date", score="eci"):
    return frame.groupby(date)[score].max().sort_index().reindex(dates).cummax().ffill()

f = pd.DataFrame(index=dates)
f["us_public"] = frontier(e[country.isin(["us", "usa", "unitedstates", "unitedstatesofamerica"])])
f["china_public"] = frontier(e[country.isin(["china", "prc", "peoplesrepublicofchina"])])
if f[["us_public", "china_public"]].isna().all().any():
    raise ValueError("No US or China frontier; inspect country labels.")
f["us_augmented"] = pd.concat([f.us_public, frontier(internal, "date", "all")], axis=1).max(axis=1)
open_mask = access.isin(["open", "openweights", "opensource", "openweight"])
closed_mask = access.isin(["closed", "closedweights", "closedsource", "closedweight"])
f["open_global"] = frontier(e[open_mask])
f["closed_global"] = frontier(e[closed_mask])
if f[["open_global", "closed_global"]].isna().all().any():
    print("Warning: check weight accessibility labels:", sorted(access.unique()))
for name in ["us_public", "us_augmented"]:
    f[name + "_gap"] = f[name] - f.china_public
    f[name + "_months"] = f[name + "_gap"] * 12 / args.rate
    # Earliest *observed* crossing within the same data, not a catch-up forecast.
    def lag(t, c):
        if pd.isna(c):
            return np.nan
        hits = f.loc[:t, name]
        hits = hits[hits >= c - 1]
        return (t - hits.index[0]).days / (365.2425 / 12) if len(hits) else np.nan
    f[name + "_elapsed_months"] = [lag(t, c) for t, c in f.china_public.items()]
f["closed_open_gap"] = f.closed_global - f.open_global
f["closed_open_months"] = f.closed_open_gap * 12 / args.rate
f.index.name = "date"
f.to_csv(out / "frontiers.csv")
events = {
    "2025-09-04": "Anthropic restrictions",
    "2026-02-23": "Anthropic disclosure",
    "2026-07-28": "OpenAI disruption",
    "2026-10-12": "Anthropic defenses",
    "2026-11-20": "OpenAI defenses",
}
for suffix, ylabel in [("gap", "ECI points"), ("months", f"Equivalent months ({args.rate:g} ECI/year)")]:
    fig, ax = plt.subplots(figsize=(10, 5))
    view = f.loc[args.start:]
    ax.step(view.index, view["us_public_" + suffix], where="post", label="US public − China public")
    ax.step(view.index, view["us_augmented_" + suffix], where="post", label="US augmented − China public")
    ax.step(view.index, view["closed_open_" + suffix], where="post", label="Global closed − open", alpha=.7)
    for date, label in events.items():
        day = pd.Timestamp(date)
        if pd.Timestamp(args.start) <= day <= end:
            ax.axvline(day, color="0.65", linestyle=":", linewidth=.8)
            ax.text(day, .98, label, transform=ax.get_xaxis_transform(), rotation=90, va="top", fontsize=7)
    ax.axhline(0, color="0.7", linewidth=.6)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.14), ncol=2, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / (suffix + ".png"), dpi=160)
    plt.close(fig)
print(f.tail(1).T.to_string())
