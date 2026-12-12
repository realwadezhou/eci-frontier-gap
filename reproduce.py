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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
URL = "https://epoch.ai/data/benchmark_data.zip"
US = ["us", "usa", "unitedstates", "unitedstatesofamerica"]
CHINA = ["china", "prc", "peoplesrepublicofchina"]

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#191919", "#666666", "#e6e6e6"
# Date, label, label row (staggered where events are close together).
EVENTS = [("2025-09-04", "Anthropic\nrestrictions", 0), ("2026-02-23", "Anthropic\ndisclosure", 0),
          ("2026-07-28", "OpenAI\ndisruption", 0), ("2026-10-12", "Anthropic\ndefenses", 1),
          ("2026-11-20", "OpenAI\ndefenses", 0)]
# Models named on the calibration chart: text offset in points, alignment.
CALIBRATION_LABELS = {"Claude 2": (8, -4, "left"), "3.5 Sonnet": (8, -10, "left"), "o1": (7, -11, "left"),
                      "GPT-5": (8, -10, "left"), "Opus 4.5": (-8, 5, "right"), "GPT-5.6 Sol": (-8, 6, "right"),
                      "Opus 5.5": (8, -11, "left"), "GPT-6 Astra": (-8, 6, "right"), "Fable 5.2": (9, -8, "left")}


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


def new_chart(title, subtitle, caption, ylabel, size=(10, 5.8), top=.76, right=.82):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=.075, right=right, top=top, bottom=.16)
    fig.text(.02, .965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(.02, .912, subtitle, fontsize=10, color=MUTED, va="top")
    fig.text(.02, .02, caption, fontsize=7.5, color=MUTED, va="bottom", linespacing=1.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    return fig, ax


def date_axis(ax, start, end):
    ax.set_xlim(pd.Timestamp(start), end)
    locator = mdates.MonthLocator(bymonth=(1, 4, 7, 10))
    ax.xaxis.set_major_locator(locator)
    ax.tick_params(axis="x", pad=8)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, show_offset=False))


def mark_events(ax, start, end):
    for date, label, row in EVENTS:
        day = pd.Timestamp(date)
        if pd.Timestamp(start) <= day <= end:
            ax.plot([day, day], [0, 1.015 + .095 * row], transform=ax.get_xaxis_transform(),
                    color="#999999", linestyle=":", linewidth=.9, clip_on=False, zorder=1)
            ax.text(day, 1.02 + .095 * row, label, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7.5, color=MUTED, linespacing=1.1)


def end_label(ax, series, color, text):
    ax.plot(series.index[-1], series.iloc[-1], "o", color=color, markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, clip_on=False, zorder=5)
    ax.annotate(text, (series.index[-1], series.iloc[-1]), xytext=(9, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK, annotation_clip=False, linespacing=1.3)


def period(args, end):
    return (f"Period shown: {pd.Timestamp(args.start):%b} {pd.Timestamp(args.start).day}, {pd.Timestamp(args.start).year} – "
            f"{end:%b} {end.day}, {end.year}; counts include earlier releases.")


def augmented_part(f, internal, args):
    """Augmented series from the day before the first internal observation; identical to public until then."""
    view = f.loc[args.start:]
    return view.loc[internal.date.min() - pd.Timedelta(days=1):] if len(internal) else view.iloc[:0]


def plot_gap(f, internal, counts, args, end, out, suffix):
    view, extra = f.loc[args.start:], augmented_part(f, internal, args)
    pub, aug = view["us_public_" + suffix], extra["us_augmented_" + suffix]
    unit = "ECI points" if suffix == "gap" else "months"
    subtitle = ("US frontier minus China's public frontier, in ECI points" if suffix == "gap" else
                f"US–China gap in equivalent months of progress, at {args.rate:g} ECI points a year")
    caption = (f"Source: Epoch AI ECI; Anthropic AECI (internal models, projected to ECI). Sample: n = {counts['us']} US and "
               f"{counts['china']} Chinese public models, {len(internal)} Anthropic internal models.\n{period(args, end)} "
               "Dotted lines: anti-distillation actions and disclosures; descriptive, not causal.")
    title = f"The US leads China by {pub.iloc[-1]:.1f} {unit} on public models"
    if len(aug):
        title += f", {aug.iloc[-1]:.1f} with internal ones"
    fig, ax = new_chart(title, subtitle, caption, "ECI points" if suffix == "gap" else "Equivalent months")
    ax.step(view.index, pub, where="post", color=BLUE, linewidth=2, zorder=4)
    end_label(ax, pub, BLUE, f"{pub.iloc[-1]:.1f}  Public models")
    if len(aug):
        ax.fill_between(extra.index, extra["us_public_" + suffix], aug, step="post", color=ORANGE, alpha=.13, linewidth=0)
        ax.step(extra.index, aug, where="post", color=ORANGE, linewidth=2, zorder=3)
        end_label(ax, aug, ORANGE, f"{aug.iloc[-1]:.1f}  Plus US internal\nmodels (projected)")
    ax.set_ylim(bottom=0)
    date_axis(ax, args.start, end)
    mark_events(ax, args.start, end)
    fig.savefig(out / (suffix + ".png"), dpi=160)
    plt.close(fig)


def plot_frontiers(f, internal, counts, args, end, out):
    view, extra = f.loc[args.start:], augmented_part(f, internal, args)
    caption = (f"Source: Epoch AI ECI; Anthropic AECI (internal models, projected to ECI). Sample: n = {counts['us']} US and "
               f"{counts['china']} Chinese public models, {len(internal)} Anthropic internal models.\n{period(args, end)} "
               "Each line is the best score to date.")
    fig, ax = new_chart("US and Chinese capability frontiers", "Best ECI score to date, by developer country",
                        caption, "ECI", top=.84)
    for name, color, label in [("us_public", BLUE, "US public"), ("china_public", "#191919", "China public")]:
        ax.step(view.index, view[name], where="post", color=color, linewidth=2, zorder=4)
        end_label(ax, view[name], color, f"{view[name].iloc[-1]:.1f}  {label}")
    if len(extra):
        ax.fill_between(extra.index, extra.us_public, extra.us_augmented, step="post", color=ORANGE, alpha=.13, linewidth=0)
        ax.step(extra.index, extra.us_augmented, where="post", color=ORANGE, linewidth=2, zorder=3)
        end_label(ax, extra.us_augmented, ORANGE, f"{extra.us_augmented.iloc[-1]:.1f}  US incl. internal\n(projected)")
    date_axis(ax, args.start, end)
    fig.savefig(out / "frontiers.png", dpi=160)
    plt.close(fig)


def plot_closed_open(f, counts, args, end, out):
    view = f.loc[args.start:]
    caption = (f"Source: Epoch AI ECI. Sample: n = {counts['closed']} closed and {counts['open']} open-weight public models, "
               f"all countries.\n{period(args, end)}")
    gap = view.closed_open_gap
    fig, ax = new_chart(f"Closed models lead open-weight ones by {gap.iloc[-1]:.1f} ECI points",
                        "Best closed model minus best open-weight model, worldwide, public models only",
                        caption, "ECI points", top=.84, right=.93)
    ax.step(view.index, gap, where="post", color=BLUE, linewidth=2, zorder=4)
    end_label(ax, gap, BLUE, f"{gap.iloc[-1]:.1f}")
    ax.set_ylim(bottom=0)
    date_axis(ax, args.start, end)
    fig.savefig(out / "closed_open.png", dpi=160)
    plt.close(fig)


def plot_calibration(pairs, internal, fits, released, out):
    """Released models on both indexes, the fitted line, and where internal models land on it."""
    fit = {row[0]: row for row in fits}
    _, n, intercept, slope, rmse, r2 = fit["all"]
    caption = (f"Source: Epoch AI ECI; Anthropic AECI (Dec 4, 2026, Figure 2; internal models also from Dec 10 reporting). "
               f"Sample: n = {n} released models on both indexes.\nPeriod: models released {released.min():%b %Y} – {released.max():%b %Y}. "
               f"Internal models have no ECI score: they are placed on the all-model line, not observed.")
    fig, ax = new_chart("Anthropic's index tracks Epoch's closely across released models",
                        f"ECI = {intercept:.2f} + {slope:.3f} × AECI   (R² = {r2:.3f}, RMSE = {rmse:.2f} ECI points)",
                        caption, "Epoch ECI", size=(9, 7.4), top=.86, right=.96)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_xlabel("Anthropic AECI", color=MUTED, fontsize=9)
    top = max(pairs.aeci.max(), internal.aeci.max() if len(internal) else 0)
    released_max = pairs.aeci.max()
    x = np.array([pairs.aeci.min() - 2, top + 4.5])
    ax.axvspan(released_max, x[1], color="#f3f3f3", zorder=0, linewidth=0)
    ax.text(released_max + .5, .02, "Beyond released\nmodels", transform=ax.get_xaxis_transform(),
            fontsize=8, color=MUTED, va="bottom")
    ax.plot(x, intercept + slope * x, color=MUTED, linewidth=1.5, zorder=2, label="Fit, all models")
    if "recent" in fit:
        _, n_recent, b0, b1, _, _ = fit["recent"]
        xr = np.array([150, x[1]])
        ax.plot(xr, b0 + b1 * xr, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2,
                label=f"Fit, AECI ≥ 150 only (n = {n_recent})")
    for company, color in [("Anthropic", ORANGE), ("OpenAI", BLUE)]:
        d = pairs[pairs.company == company]
        ax.plot(d.aeci, d.eci, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.2,
                zorder=4, label=f"{company}, released (n = {len(d)})")
    if len(internal):
        ax.plot(internal.aeci, internal["all"], "D", markerfacecolor="white", markeredgecolor=ORANGE,
                markeredgewidth=1.6, markersize=7, zorder=3, label=f"Anthropic, internal, projected (n = {len(internal)})")
    for r in pairs.itertuples():
        if r.aeci_model in CALIBRATION_LABELS:
            dx, dy, ha = CALIBRATION_LABELS[r.aeci_model]
            ax.annotate(r.epoch_model, (r.aeci, r.eci), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=8.5, color=INK)
    for r in internal[internal.model == "Model 7"].itertuples():
        ax.annotate(f"Model 7 ({r.all:.1f} projected)", (r.aeci, r.all), xytext=(-9, 4),
                    textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.set_xlim(*x)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.savefig(out / "calibration.png", dpi=160)
    plt.close(fig)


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
    f["us_public"] = frontier(e[e.public & country.isin(US)])
    f["china_public"] = frontier(e[e.public & country.isin(CHINA)])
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
    public = e[e.public]
    counts = {"us": int(country[e.public].isin(US).sum()), "china": int(country[e.public].isin(CHINA).sum()),
              "open": int(public.open.sum()), "closed": int((~public.open).sum())}
    plot_gap(f, internal, counts, args, end, out, "gap")
    plot_gap(f, internal, counts, args, end, out, "months")
    plot_frontiers(f, internal, counts, args, end, out)
    plot_closed_open(f, counts, args, end, out)
    plot_calibration(pairs, internal, fits, a.date[a.model.isin(pairs.aeci_model)], out)
    print(pd.DataFrame(fits, columns=["sample", "n", "intercept", "slope", "rmse", "r2"]).to_string(index=False))
    print(internal[["model", "aeci", "all"]].to_string(index=False))
    print(f.tail(1).T.to_string())


if __name__ == "__main__":
    main()
