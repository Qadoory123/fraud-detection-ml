"""Exploratory analysis of the credit card fraud dataset.

Run from the project root:

    python -m src.eda

Downloads the dataset on first use (see ``src/data.py``), writes summary
statistics to ``reports/eda_summary.json`` and figures to ``figures/``.
Every number reported in the README comes from that JSON file.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import FEATURES, PROJECT_ROOT, TARGET, load_dataset

FIGURES_DIR = PROJECT_ROOT / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

LEGIT_COLOUR = "#4C78A8"
FRAUD_COLOUR = "#E45756"


def class_balance(frame: pd.DataFrame) -> dict:
    counts = frame[TARGET].value_counts().sort_index()
    total = int(counts.sum())
    fraud = int(counts.get(1, 0))
    legit = int(counts.get(0, 0))
    return {
        "total": total,
        "legitimate": legit,
        "fraud": fraud,
        "fraud_rate_percent": round(100.0 * fraud / total, 4) if total else 0.0,
        "legitimate_per_fraud": round(legit / fraud, 1) if fraud else None,
        # Accuracy of the useless "always legitimate" classifier. This is
        # why accuracy is the wrong metric for this problem.
        "always_legitimate_accuracy_percent": round(100.0 * legit / total, 4)
        if total
        else 0.0,
    }


def quality_checks(frame: pd.DataFrame) -> dict:
    duplicated = frame.duplicated(keep=False)
    # Exact duplicate feature rows carrying different labels would put a
    # hard ceiling on any classifier and must be handled before splitting.
    feature_dupes = frame.duplicated(subset=FEATURES, keep=False)
    conflicting = 0
    if feature_dupes.any():
        labels_per_row = (
            frame.loc[feature_dupes].groupby(FEATURES, dropna=False)[TARGET].nunique()
        )
        conflicting = int((labels_per_row > 1).sum())
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_values": int(frame.isna().sum().sum()),
        "infinite_values": int(np.isinf(frame.select_dtypes("number")).sum().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "rows_in_duplicate_groups": int(duplicated.sum()),
        "duplicate_feature_groups_with_conflicting_labels": conflicting,
        "constant_columns": [
            c for c in frame.columns if frame[c].nunique(dropna=False) <= 1
        ],
    }


def amount_and_time_by_class(frame: pd.DataFrame) -> dict:
    summary = {}
    for label, name in [(0, "legitimate"), (1, "fraud")]:
        subset = frame.loc[frame[TARGET] == label]
        summary[name] = {
            "amount_mean": round(float(subset["Amount"].mean()), 2),
            "amount_median": round(float(subset["Amount"].median()), 2),
            "amount_p95": round(float(subset["Amount"].quantile(0.95)), 2),
            "amount_max": round(float(subset["Amount"].max()), 2),
            "amount_zero_count": int((subset["Amount"] == 0).sum()),
            "time_min_seconds": int(subset["Time"].min()),
            "time_max_seconds": int(subset["Time"].max()),
        }
    summary["time_span_hours"] = round(
        float((frame["Time"].max() - frame["Time"].min()) / 3600), 2
    )
    return summary


def hourly_pattern(frame: pd.DataFrame) -> pd.DataFrame:
    hourly = frame.assign(hour=(frame["Time"] // 3600).astype(int))
    table = hourly.groupby("hour")[TARGET].agg(
        transactions="size", fraud="sum", fraud_rate="mean"
    )
    table["fraud_rate_percent"] = 100.0 * table["fraud_rate"]
    return table.reset_index()


def feature_separation(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean difference (Cohen's d) between the two classes.

    A quick, model-free ranking of which single features differ most
    between fraud and legitimate transactions. It is descriptive only:
    it uses the whole dataset, so it must never drive feature selection
    before a train/test split.
    """
    fraud = frame.loc[frame[TARGET] == 1, FEATURES]
    legit = frame.loc[frame[TARGET] == 0, FEATURES]
    pooled_sd = np.sqrt((fraud.var(ddof=1) + legit.var(ddof=1)) / 2)
    d = (fraud.mean() - legit.mean()) / pooled_sd.replace(0, np.nan)
    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "cohens_d": d.values,
            "abs_cohens_d": d.abs().values,
            "fraud_mean": fraud.mean().values,
            "legitimate_mean": legit.mean().values,
        }
    )
    return table.sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)


def summarise(frame: pd.DataFrame) -> dict:
    hourly = hourly_pattern(frame)
    separation = feature_separation(frame)
    busiest = hourly.loc[hourly["transactions"].idxmax()]
    highest_rate = hourly.loc[hourly["fraud_rate_percent"].idxmax()]
    return {
        "class_balance": class_balance(frame),
        "quality": quality_checks(frame),
        "amount_and_time": amount_and_time_by_class(frame),
        "hourly": {
            "hours_covered": int(hourly["hour"].nunique()),
            "busiest_hour": int(busiest["hour"]),
            "busiest_hour_transactions": int(busiest["transactions"]),
            "highest_fraud_rate_hour": int(highest_rate["hour"]),
            "highest_fraud_rate_percent": round(
                float(highest_rate["fraud_rate_percent"]), 4
            ),
            "highest_fraud_rate_hour_fraud_count": int(highest_rate["fraud"]),
        },
        "top_separating_features": [
            {
                "feature": row.feature,
                "cohens_d": round(float(row.cohens_d), 3),
            }
            for row in separation.head(8).itertuples()
        ],
    }


# --- Figures ---------------------------------------------------------------


def plot_class_balance(frame: pd.DataFrame, path: Path) -> None:
    balance = class_balance(frame)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(
        ["Legitimate", "Fraud"],
        [balance["legitimate"], balance["fraud"]],
        color=[LEGIT_COLOUR, FRAUD_COLOUR],
    )
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title(
        "Class balance: fraud is "
        f"{balance['fraud_rate_percent']:.3f}% of transactions"
    )
    for bar, value in zip(bars, [balance["legitimate"], balance["fraud"]]):
        ax.annotate(
            f"{value:,}",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center",
            va="bottom",
        )
    ax.set_ylim(1, balance["legitimate"] * 4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_amount_by_class(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for label, name, colour in [
        (0, "Legitimate", LEGIT_COLOUR),
        (1, "Fraud", FRAUD_COLOUR),
    ]:
        amounts = frame.loc[frame[TARGET] == label, "Amount"]
        axes[0].hist(
            np.log1p(amounts), bins=50, alpha=0.65, label=name, color=colour,
            density=True,
        )
    axes[0].set_xlabel("log(1 + Amount)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Transaction amount distribution")
    axes[0].legend()

    data = [
        np.log1p(frame.loc[frame[TARGET] == label, "Amount"]) for label in (0, 1)
    ]
    boxes = axes[1].boxplot(data, tick_labels=["Legitimate", "Fraud"], patch_artist=True)
    for patch, colour in zip(boxes["boxes"], [LEGIT_COLOUR, FRAUD_COLOUR]):
        patch.set_facecolor(colour)
        patch.set_alpha(0.65)
    axes[1].set_ylabel("log(1 + Amount)")
    axes[1].set_title("Amount spread by class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fraud_over_time(frame: pd.DataFrame, path: Path) -> None:
    hourly = hourly_pattern(frame)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(
        hourly["hour"], hourly["transactions"], color=LEGIT_COLOUR, alpha=0.55,
        label="Transactions per hour",
    )
    ax.set_xlabel("Hour since first transaction")
    ax.set_ylabel("Transactions")
    rate_ax = ax.twinx()
    rate_ax.plot(
        hourly["hour"], hourly["fraud_rate_percent"], color=FRAUD_COLOUR,
        marker="o", markersize=3, label="Fraud rate (%)",
    )
    rate_ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Transaction volume and fraud rate over the two days")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = rate_ax.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_separation(frame: pd.DataFrame, path: Path) -> None:
    separation = feature_separation(frame).head(12).iloc[::-1]
    colours = [
        FRAUD_COLOUR if d < 0 else LEGIT_COLOUR for d in separation["cohens_d"]
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(separation["feature"], separation["cohens_d"], color=colours)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cohen's d (fraud mean minus legitimate mean, standardised)")
    ax.set_title("Features that differ most between fraud and legitimate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    frame = load_dataset()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = summarise(frame)
    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    plot_class_balance(frame, FIGURES_DIR / "class_balance.png")
    plot_amount_by_class(frame, FIGURES_DIR / "amount_by_class.png")
    plot_fraud_over_time(frame, FIGURES_DIR / "fraud_over_time.png")
    plot_feature_separation(frame, FIGURES_DIR / "feature_separation.png")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {summary_path} and 4 figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
