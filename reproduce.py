"""Reproduce the comparison using Epoch's published general ECI estimates."""
import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
URL = "https://epoch.ai/data/benchmark_data.zip"


def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def model_key(s):
    return key(re.sub(r"^claude\s+", "", str(s), flags=re.I))


def column(df, *names, required=True):
    for name in names:
        matches = [c for c in df.columns if key(c) == key(name)]
        if len(matches) == 1:
            return df[matches[0]]
    if required:
        raise ValueError(f"Missing column {names}; available: {list(df.columns)}")
    return pd.Series(pd.NA, index=df.index, dtype="object")


def normalize(raw):
    return pd.DataFrame({
        "model": column(raw, "model_group", "model", "display_name", "model_name"),
        "organization": column(raw, "organization", "lab", "developer", required=False),
        "country": column(raw, "country", "country (of organization)", "country_group", required=False),
        "accessibility": column(raw, "accessibility", "model_accessibility", "weight_access", "weight_accessibility", required=False),
        "release_date": column(raw, "release_date", "date", "version_release_date"),
        "eci": column(raw, "general_eci", "eci", "eci_score", "general_eci_score"),
    })


def load_epoch(source):
    if source == URL:
        with urlopen(Request(URL, headers={"User-Agent": "eci-frontier-gap/1.0"}), timeout=90) as r:
            data = r.read()
    else:
        data = Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return normalize(pd.read_csv(io.BytesIO(data))), digest
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        score_files = [n for n in z.namelist() if n.endswith("epoch_capabilities_index/eci_scores.csv")]
        if len(score_files) != 1:
            raise ValueError(f"Expected one published general ECI table, found {score_files}")
        e = normalize(pd.read_csv(z.open(score_files[0])))
        if e[["organization", "country", "accessibility"]].isna().any().any():
            meta_files = [n for n in z.namelist() if n.rsplit("/", 1)[-1] == "model_metadata.csv"]
            if len(meta_files) != 1:
                raise ValueError(f"Expected one model_metadata.csv, found {meta_files}")
            m = pd.read_csv(z.open(meta_files[0]))
            m = pd.DataFrame({
                "model": column(m, "model_group"),
                "organization": column(m, "organization"),
                "country": column(m, "country", "country (of organization)"),
                "accessibility": column(m, "accessibility", "model_accessibility"),
            })
            # Only unambiguous group metadata; never guess across variants.
            def unique_value(s):
                values = s.dropna().astype(str).str.strip().unique()
                return values[0] if len(values) == 1 else pd.NA
            m = m.groupby("model")[["organization", "country", "accessibility"]].agg(unique_value)
            for c in m.columns:
                e[c] = e[c].fillna(e.model.map(m[c]))
        return e, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch", default=str(ROOT / "epoch.csv") if (ROOT / "epoch.csv").exists() else URL,
                   help="Official Epoch ZIP, published general ECI CSV, or frozen normalized epoch.csv")
    p.add_argument("--as-of", default="2026-12-09")
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--rate", type=float, default=16.6)
    args = p.parse_args()
    if args.rate <= 0:
        p.error("--rate must be positive")
    end = pd.Timestamp(args.as_of)
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    e, digest = load_epoch(args.epoch)
    e["release_date"] = pd.to_datetime(e.release_date, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    e["eci"] = pd.to_numeric(e.eci, errors="coerce")
    if e[["model", "release_date", "eci"]].isna().any().any():
        raise ValueError("Missing model, date or general ECI: inspect the input table.")
    e = e[e.release_date <= end].drop_duplicates().sort_values(["release_date", "model"]).reset_index(drop=True)
    if e.model.duplicated().any():
        raise ValueError("Multiple ECI records for a model group; use the general ECI group-level score table.")
    e.to_csv(out / "epoch_used.csv", index=False)
    (out / "source.json").write_text(json.dumps({"source": args.epoch, "sha256": digest,
        "as_of": args.as_of, "rate": args.rate, "model_rows": len(e)}, indent=2) + "\n")
    # Public access defined positively; unknown access is excluded and visible in the snapshot.
    access = e.accessibility.map(key)
    is_open = access.str.startswith("openweight") | access.isin(["open", "opensource"])
    is_closed = access.isin(["closed", "closedweights", "closedweight", "closedsource", "apiaccess", "hostedaccessnoapi", "hostedaccess", "webinterface"])
    e["public"] = is_open | is_closed
    e["open"] = is_open
    if (~e.public).any():
        print("Excluded access labels:", e.loc[~e.public, "accessibility"].value_counts(dropna=False).to_dict())
    a = pd.read_csv(ROOT / "anthropic_figure_2.csv")
    a["date"] = pd.to_datetime(a.date_month + "-01") + pd.offsets.MonthEnd(0)
    a = a[a.date <= end].copy()
    e["key"], e["lab"] = e.model.map(model_key), e.organization.map(key)
    pairs, unmatched = [], []
    for r in a[a.series != "internal models"].itertuples():
        candidates = e[(e.key == model_key(r.model)) & (e.lab == key(r.company)) & e.public]
        if r.model == "Fable 5.1":
            unmatched.append((r.company, r.model, "different checkpoint per Figure 2 caption"))
        elif len(candidates) != 1:
            unmatched.append((r.company, r.model, f"{len(candidates)} exact matches"))
        else:
            m = candidates.iloc[0]
            pairs.append((r.company, r.model, m.model, r.aeci, m.eci))
    pairs = pd.DataFrame(pairs, columns=["company", "aeci_model", "epoch_model", "aeci", "eci"])
    pairs.to_csv(out / "matches.csv", index=False)
    pd.DataFrame(unmatched, columns=["company", "model", "reason"]).to_csv(out / "unmatched.csv", index=False)
    if len(pairs) < 3:
        raise ValueError("Too few exact released-model matches; inspect audit CSVs.")
    # Preserve the original December 4 calibration and use the December 10
    # reporting only to refine the internal trajectory. Model 7 supersedes the
    # rounded November observation (same chart vintage); do not count it twice.
    internal = a[(a.series == "internal models") &
                 (a.model != "Internal model Nov 2026")].copy()
    internal["source"] = "Dec 4 Figure 2 (month precision)"
    updates = pd.read_csv(ROOT / "anthropic_internal_updates.csv")
    updates["date"] = pd.to_datetime(updates.date, format="%Y-%m-%d")
    updates["date_month"] = updates.date.dt.strftime("%Y-%m")
    updates["company"] = "Anthropic"
    updates["series"] = "internal models"
    updates["source"] = "Dec 10 Figure 1 reporting (screenshot transcription)"
    internal = pd.concat([internal, updates[updates.date <= end]], ignore_index=True)
    internal = internal.sort_values("date").reset_index(drop=True)
    fits = []
    for name, sample in [("all", pairs), ("anthropic", pairs[pairs.company == "Anthropic"]),
                         ("recent", pairs[pairs.aeci >= 150]),
                         ("recent_anthropic", pairs[(pairs.company == "Anthropic") & (pairs.aeci >= 150)])]:
        if len(sample) < 3 or sample.aeci.nunique() < 2:
            continue
        slope, intercept = np.polyfit(sample.aeci, sample.eci, 1)
        residual = sample.eci - (intercept + slope * sample.aeci)
        rmse = np.sqrt(np.mean(residual ** 2))
        r2 = 1 - np.sum(residual ** 2) / np.sum((sample.eci - sample.eci.mean()) ** 2)
        fits.append((name, len(sample), intercept, slope, rmse, r2))
        internal[name] = intercept + slope * internal.aeci
    pd.DataFrame(fits, columns=["sample", "n", "intercept", "slope", "rmse", "r2"]).to_csv(out / "fits.csv", index=False)
    internal.to_csv(out / "internal.csv", index=False)
    dates = pd.date_range(e.release_date.min(), end, freq="D")
    country = e.country.map(key)

    def frontier(frame, date="release_date", score="eci"):
        return frame.groupby(date)[score].max().reindex(dates).cummax().ffill()

    f = pd.DataFrame(index=dates)
    f["us_public"] = frontier(e[e.public & country.isin(["us", "usa", "unitedstates", "unitedstatesofamerica"])])
    f["china_public"] = frontier(e[e.public & country.isin(["china", "prc", "peoplesrepublicofchina"])])
    f["us_augmented"] = pd.concat([f.us_public, frontier(internal, "date", "all")], axis=1).max(axis=1)
    f["open_global"] = frontier(e[e.public & e.open])
    f["closed_global"] = frontier(e[e.public & ~e.open])
    if f[["us_public", "china_public", "open_global", "closed_global"]].isna().all().any():
        raise ValueError("Missing frontier group: inspect country and accessibility metadata.")
    for name, us, cn in [("us_public", "us_public", "china_public"),
                         ("us_augmented", "us_augmented", "china_public"),
                         ("closed_open", "closed_global", "open_global")]:
        f[name + "_gap"] = f[us] - f[cn]
        f[name + "_months"] = f[name + "_gap"] * 12 / args.rate
        # Calendar lag since first crossing; NaN if not reached.
        def lag(t, score):
            if pd.isna(score):
                return np.nan
            hits = f.loc[:t, us]
            hits = hits[hits >= score - 1]
            return (t - hits.index[0]).days / (365.2425 / 12) if len(hits) else np.nan
        f[name + "_elapsed_months"] = [lag(t, s) for t, s in f[cn].items()]
    f.index.name = "date"
    f.to_csv(out / "frontiers.csv")
    events = {"2025-09-04": "Anthropic restrictions", "2026-02-23": "Anthropic disclosure",
              "2026-07-28": "OpenAI disruption", "2026-10-12": "Anthropic defenses", "2026-11-20": "OpenAI defenses"}
    for suffix, ylabel in [("gap", "ECI points"), ("months", f"Equivalent months ({args.rate:g} ECI/year)")]:
        fig, ax = plt.subplots(figsize=(10, 5))
        view = f.loc[args.start:]
        for name, label in [("us_public", "US public − China public"), ("us_augmented", "US augmented − China public"), ("closed_open", "Global closed − open")]:
            ax.step(view.index, view[name + "_" + suffix], where="post", label=label)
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
    print(pd.DataFrame(fits, columns=["sample", "n", "intercept", "slope", "rmse", "r2"]).to_string(index=False))
    print(internal[["model", "aeci", "all"]].to_string(index=False))
    print(f.tail(1).T.to_string())


if __name__ == "__main__":
    main()
