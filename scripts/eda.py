"""EDA figures used in the report.  python scripts/eda.py -> reports/figures/*.png"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate import config as C
from freight_rate.cleaning import LabelOutlierFilter
from freight_rate.io import load_train, load_validation
from freight_rate.models import BaselineModel

OUT = C.REPORTS_DIR / "figures"
INK, ACCENT, MUTED = "#1F2A30", "#064A56", "#C2553A"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E8EA", linewidth=0.8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = load_train(), load_validation()
    filt = LabelOutlierFilter().fit(train)
    ratio = filt.ratio(train)

    # 1. Label outliers: bimodal ratio with an empty gap
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    ax.hist(np.log2(ratio), bins=120, color=ACCENT)
    for b in (0.5, 2.0):
        ax.axvline(np.log2(b), color=MUTED, ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("log2(rate-per-mile / equipment x distance-band median)")
    ax.set_ylabel("loads (log scale)")
    style(ax, f"Corrupted labels separate cleanly: {int(filt.is_outlier(train).sum())} rows outside 0.5x-2x")
    fig.tight_layout(); fig.savefig(OUT / "label_outliers.png"); plt.close(fig)

    # 2. Market index and residual rate level over time
    clean = train.loc[~filt.is_outlier(train)]
    rel = np.log(clean[C.TARGET] / BaselineModel().fit(clean).predict(clean))
    daily = pd.DataFrame({"date": clean[C.DATE_COL], "rel": rel, "mi": clean["market_index"]}).groupby("date").mean()
    vmi = val.groupby(C.DATE_COL)["market_index"].mean()
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    ax.plot(daily.index, daily["mi"], color=ACCENT, lw=1, label="market_index (train)")
    ax.plot(vmi.index, vmi, color=ACCENT, lw=1, ls=":", label="market_index (validation)")
    ax2 = ax.twinx()
    ax2.plot(daily.index, daily["rel"].rolling(14, center=True).mean() * 100, color=MUTED, lw=1.8, label="rate vs baseline, 14d avg (%)")
    ax.set_ylabel("market_index"); ax2.set_ylabel("rate vs baseline (%)")
    ax2.spines[["top"]].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", frameon=False)
    style(ax, "Seasonality via market_index; rates also drift up (~0.6%/month)")
    fig.tight_layout(); fig.savefig(OUT / "market_and_trend.png"); plt.close(fig)

    # 3. Rate-per-mile by distance and equipment
    c = clean.assign(rpm=clean[C.TARGET] / clean["distance"])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    bins = np.arange(0, 3400, 100)
    for eq, col in zip(C.EQUIPMENT_TYPES, (ACCENT, "#7A9E7E", MUTED)):
        s = c[c.equipment == eq]
        med = s.groupby(pd.cut(s.distance, bins), observed=True).rpm.median()
        ax.plot([iv.mid for iv in med.index], med.values, color=col, lw=1.8, label=eq)
    ax.set_xlabel("distance (miles)"); ax.set_ylabel("median $ per mile")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Rate-per-mile falls with distance; Reefer > Flatbed > Dry Van")
    fig.tight_layout(); fig.savefig(OUT / "rpm_by_distance.png"); plt.close(fig)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
