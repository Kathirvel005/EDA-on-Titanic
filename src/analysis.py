"""
Reusable Exploratory Data Analysis (EDA) module for the Titanic dataset.

InternCircle Data Science & AI Internship - Project 01
Provides modular functions for data loading (with local CSV fallback),
data quality inspection, cleaning, statistical aggregation, visualization,
and exporting submission-ready outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

AGE_BINS = [0, 12, 18, 40, 60, 100]
AGE_LABELS = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]
NUMERIC_CORR_COLS = ["survived", "pclass", "age", "sibsp", "parch", "fare"]


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


def configure_plot_style() -> None:
    """Configure consistent, publication-ready Matplotlib and Seaborn styles."""
    sns.set_theme(style="whitegrid", context="notebook", palette="Set2")
    plt.rcParams.update(
        {
            "figure.figsize": (9, 5),
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def load_titanic_data(fallback_csv: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """
    Load the Titanic dataset from Seaborn, with a local CSV fallback.

    Parameters
    ----------
    fallback_csv : str | Path | None
        Optional path to a local CSV copy of the Titanic dataset used if
        Seaborn's online dataset download fails.

    Returns
    -------
    tuple[pd.DataFrame, str]
        Loaded DataFrame and a description of the data source used.
    """
    default_fallback = get_project_root() / "data" / "titanic.csv"
    csv_path = Path(fallback_csv) if fallback_csv is not None else default_fallback

    try:
        df = sns.load_dataset("titanic")
        return df, "seaborn.load_dataset('titanic')"
    except Exception as exc:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            return df, f"local CSV fallback ({csv_path})"
        raise RuntimeError(
            f"Unable to load Titanic dataset via Seaborn ({exc}) and no local "
            f"fallback CSV was found at '{csv_path}'. See data/README.md for setup."
        ) from exc


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Perform a comprehensive data quality inspection without mutating the input.

    Returns shape, column names, missing value table, duplicate summary,
    data types, unique counts, and basic consistency checks.
    """
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)

    quality_table = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null_count": df.notnull().sum(),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_values": df.nunique(dropna=True),
        }
    )

    dup_count, dup_rows = check_duplicates(df)

    validity_checks = {
        "negative_or_zero_age": int((df["age"] <= 0).sum()) if "age" in df else 0,
        "age_above_100": int((df["age"] > 100).sum()) if "age" in df else 0,
        "negative_fare": int((df["fare"] < 0).sum()) if "fare" in df else 0,
        "zero_fare_count": int((df["fare"] == 0).sum()) if "fare" in df else 0,
        "negative_sibsp": int((df["sibsp"] < 0).sum()) if "sibsp" in df else 0,
        "negative_parch": int((df["parch"] < 0).sum()) if "parch" in df else 0,
    }

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "quality_table": quality_table,
        "duplicate_count": dup_count,
        "duplicate_rows": dup_rows,
        "validity_checks": validity_checks,
    }


def check_duplicates(df: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """
    Identify exact duplicate rows and return both the count and matching rows.

    Returns
    -------
    tuple[int, pd.DataFrame]
        Total count of extra duplicate rows (`duplicated().sum()`) and a
        DataFrame containing all occurrences (`keep=False`) for investigation.
    """
    dup_count = int(df.duplicated().sum())
    dup_rows = df[df.duplicated(keep=False)].copy()
    return dup_count, dup_rows


def add_age_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add an ordered `age_group` categorical column using pd.cut()."""
    result = df.copy()
    result["age_group"] = pd.cut(
        result["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )
    return result


def clean_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply documented data cleaning rules to a copy of the Titanic DataFrame.

    Cleaning steps:
    1. Preserve original data by operating on a copy.
    2. Impute missing `age` values with the median age grouped by `pclass` and `sex`.
    3. Impute missing `embarked` (and matching `embark_town`, if present) with the mode.
    4. Drop `deck` due to excessive missingness (~77%).
    5. Add `age_group` bins for grouped survival analysis.
    """
    cleaned = df.copy()

    # 1. Median age imputation grouped by passenger class and sex
    cleaned["age"] = cleaned["age"].fillna(
        cleaned.groupby(["pclass", "sex"], observed=False)["age"].transform("median")
    )

    # 2. Mode imputation for embarkation port (and matching town name if present)
    embarked_mode = cleaned["embarked"].mode()[0]
    cleaned["embarked"] = cleaned["embarked"].fillna(embarked_mode)

    if "embark_town" in cleaned.columns and cleaned["embark_town"].isnull().any():
        town_mode = cleaned["embark_town"].mode()[0]
        cleaned["embark_town"] = cleaned["embark_town"].fillna(town_mode)

    # 3. Drop high-missingness deck column
    if "deck" in cleaned.columns:
        cleaned = cleaned.drop(columns=["deck"])

    # 4. Derive age groups on cleaned age column
    cleaned = add_age_groups(cleaned)

    return cleaned


def _grouped_survival_table(df: pd.DataFrame, group_col: str | list[str]) -> pd.DataFrame:
    """Compute passenger count, survivor count, and survival rate (%) by group."""
    grouped = (
        df.groupby(group_col, observed=False)["survived"]
        .agg(total_passengers="count", survivors="sum", survival_rate="mean")
        .reset_index()
    )
    grouped["non_survivors"] = grouped["total_passengers"] - grouped["survivors"]
    grouped["survival_pct"] = (grouped["survival_rate"] * 100).round(2)
    return grouped


def compute_survival_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute demographic summaries and grouped survival statistics on cleaned data.
    """
    working_df = df if "age_group" in df.columns else add_age_groups(df)

    total_passengers = int(len(working_df))
    total_survivors = int(working_df["survived"].sum())
    total_non_survivors = total_passengers - total_survivors
    overall_survival_pct = round((total_survivors / total_passengers) * 100, 2)

    by_sex = _grouped_survival_table(working_df, "sex").sort_values(
        "survival_pct", ascending=False
    )
    by_pclass = _grouped_survival_table(working_df, "pclass").sort_values("pclass")
    by_age_group = _grouped_survival_table(working_df, "age_group")
    by_pclass_sex = _grouped_survival_table(working_df, ["pclass", "sex"])

    by_embarked = (
        working_df.groupby("embarked", observed=False)
        .agg(
            passenger_count=("survived", "count"),
            survival_pct=("survived", lambda s: round(s.mean() * 100, 2)),
        )
        .reset_index()
        .sort_values("passenger_count", ascending=False)
    )

    fare_by_survival = (
        working_df.groupby("survived")["fare"]
        .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
        .round(2)
    )

    age_by_survival = (
        working_df.groupby("survived")["age"]
        .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
        .round(2)
    )

    numeric_cols = [c for c in NUMERIC_CORR_COLS if c in working_df.columns]
    correlation_matrix = working_df[numeric_cols].corr().round(3)

    return {
        "total_passengers": total_passengers,
        "total_survivors": total_survivors,
        "total_non_survivors": total_non_survivors,
        "overall_survival_pct": overall_survival_pct,
        "sex_counts": working_df["sex"].value_counts(),
        "pclass_counts": working_df["pclass"].value_counts().sort_index(),
        "embarked_counts": working_df["embarked"].value_counts(),
        "age_summary": working_df["age"].describe().round(2),
        "by_sex": by_sex,
        "by_pclass": by_pclass,
        "by_age_group": by_age_group,
        "by_pclass_sex": by_pclass_sex,
        "by_embarked": by_embarked,
        "fare_by_survival": fare_by_survival,
        "age_by_survival": age_by_survival,
        "correlation_matrix": correlation_matrix,
    }


def _annotate_bars(ax: plt.Axes, fmt: str = "{:.0f}") -> None:
    """Attach clean value labels above vertical bar patches."""
    for patch in ax.patches:
        height = patch.get_height()
        if np.isnan(height) or height == 0:
            continue
        ax.annotate(
            fmt.format(height),
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )


def generate_charts(
    df: pd.DataFrame, figures_dir: str | Path, show: bool = False
) -> list[Path]:
    """
    Create and save the 8 required EDA charts into `figures_dir`.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic DataFrame.
    figures_dir : str | Path
        Output directory where PNG figures will be written.
    show : bool
        Whether to display figures inline (True in notebooks, False in CLI scripts).

    Returns
    -------
    list[Path]
        Paths to all saved PNG charts.
    """
    configure_plot_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    plot_df = df.copy()
    plot_df["survival_label"] = plot_df["survived"].map(
        {0: "Did Not Survive (0)", 1: "Survived (1)"}
    )

    def _finalize(filename: str) -> None:
        path = out_dir / filename
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        saved_paths.append(path)
        if show:
            plt.show()
        plt.close()

    # 1. Passenger survival count
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(
        data=plot_df,
        x="survival_label",
        hue="survival_label",
        palette={"Did Not Survive (0)": "#d95f5f", "Survived (1)": "#4c9f70"},
        legend=False,
        ax=ax,
    )
    ax.set_title("Passenger Survival Count on the Titanic")
    ax.set_xlabel("Survival Outcome")
    ax.set_ylabel("Number of Passengers")
    _annotate_bars(ax)
    _finalize("01_survival_count.png")

    # 2. Survival by gender
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=plot_df,
        x="sex",
        hue="survival_label",
        palette={"Did Not Survive (0)": "#d95f5f", "Survived (1)": "#4c9f70"},
        ax=ax,
    )
    ax.set_title("Titanic Survival Count by Gender")
    ax.set_xlabel("Passenger Gender")
    ax.set_ylabel("Number of Passengers")
    ax.legend(title="Outcome")
    _annotate_bars(ax)
    _finalize("02_survival_by_gender.png")

    # 3. Survival by passenger class
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=plot_df,
        x="pclass",
        hue="survival_label",
        palette={"Did Not Survive (0)": "#d95f5f", "Survived (1)": "#4c9f70"},
        ax=ax,
    )
    ax.set_title("Titanic Survival Count by Passenger Class")
    ax.set_xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
    ax.set_ylabel("Number of Passengers")
    ax.legend(title="Outcome")
    _annotate_bars(ax)
    _finalize("03_survival_by_pclass.png")

    # 4. Age distribution histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=plot_df, x="age", bins=30, kde=True, color="#3b7ddd", ax=ax)
    ax.axvline(
        plot_df["age"].median(),
        color="#d95f02",
        linestyle="--",
        linewidth=1.6,
        label=f"Median Age ({plot_df['age'].median():.1f} yrs)",
    )
    ax.set_title("Age Distribution of Titanic Passengers (After Imputation)")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Number of Passengers")
    ax.legend()
    _finalize("04_age_distribution.png")

    # 5. Age distribution by survival
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        data=plot_df,
        x="age",
        hue="survival_label",
        bins=30,
        kde=True,
        element="step",
        palette={"Did Not Survive (0)": "#d95f5f", "Survived (1)": "#4c9f70"},
        ax=ax,
    )
    ax.set_title("Age Distribution by Survival Outcome")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Number of Passengers")
    _finalize("05_age_distribution_by_survival.png")

    # 6. Fare distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=plot_df, x="fare", bins=40, kde=True, color="#2b8cbe", ax=ax)
    ax.axvline(
        plot_df["fare"].median(),
        color="#e6550d",
        linestyle="--",
        linewidth=1.6,
        label=f"Median Fare (${plot_df['fare'].median():.2f})",
    )
    ax.set_title("Ticket Fare Distribution of Titanic Passengers")
    ax.set_xlabel("Fare (British Pounds)")
    ax.set_ylabel("Number of Passengers")
    ax.legend()
    _finalize("06_fare_distribution.png")

    # 7. Passenger class distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(
        data=plot_df,
        x="pclass",
        hue="pclass",
        palette="Blues_d",
        legend=False,
        ax=ax,
    )
    ax.set_title("Passenger Distribution Across Ticket Classes")
    ax.set_xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
    ax.set_ylabel("Number of Passengers")
    _annotate_bars(ax)
    _finalize("07_pclass_distribution.png")

    # 8. Correlation heatmap for relevant numerical columns
    numeric_cols = [c for c in NUMERIC_CORR_COLS if c in plot_df.columns]
    corr = plot_df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numerical Titanic Features")
    ax.set_xlabel("Features")
    ax.set_ylabel("Features")
    _finalize("08_correlation_heatmap.png")

    return saved_paths


def save_cleaned_data(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save the cleaned Titanic DataFrame to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def generate_summary_report(
    stats: dict[str, Any], inspection: dict[str, Any], output_path: str | Path
) -> Path:
    """Write a structured plain-text summary of verified EDA findings."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sex_rates = stats["by_sex"].set_index("sex")["survival_pct"].to_dict()
    class_rates = stats["by_pclass"].set_index("pclass")["survival_pct"].to_dict()
    age_rates = stats["by_age_group"].set_index("age_group")["survival_pct"].to_dict()
    fare_tbl = stats["fare_by_survival"]

    lines = [
        "======================================================================",
        "INTERNCIRCLE DATA SCIENCE & AI INTERNSHIP - PROJECT 01",
        "EXPLORATORY DATA ANALYSIS (EDA) ON THE TITANIC DATASET",
        "======================================================================",
        "",
        "1. DATASET OVERVIEW",
        f"   - Raw dataset shape: {inspection['shape'][0]} rows x {inspection['shape'][1]} columns",
        f"   - Exact duplicate rows detected: {inspection['duplicate_count']} "
        "(retained after investigation because Seaborn's Titanic subset omits names/ticket IDs)",
        f"   - Total survivors: {stats['total_survivors']} / {stats['total_passengers']} "
        f"({stats['overall_survival_pct']:.2f}%)",
        f"   - Total non-survivors: {stats['total_non_survivors']} / {stats['total_passengers']} "
        f"({100 - stats['overall_survival_pct']:.2f}%)",
        "",
        "2. RESEARCH QUESTION ANSWERS (COMPUTED FROM CLEANED DATA)",
        f"   Q1 (Gender & Survival): Female passengers had a survival rate of "
        f"{sex_rates.get('female', 0):.2f}%, compared with {sex_rates.get('male', 0):.2f}% "
        "for male passengers.",
        f"   Q2 (Class & Survival): 1st class had a survival rate of "
        f"{class_rates.get(1, 0):.2f}%, 2nd class had {class_rates.get(2, 0):.2f}%, "
        f"and 3rd class had {class_rates.get(3, 0):.2f}%.",
        "   Q3 (Age & Survival): Survival rates by age group were -> "
        + ", ".join(f"{grp}: {pct:.2f}%" for grp, pct in age_rates.items())
        + ".",
        "",
        "3. FARE COMPARISON BY SURVIVAL",
        f"   - Survivors: mean fare = ${fare_tbl.loc[1, 'mean']:.2f}, "
        f"median fare = ${fare_tbl.loc[1, 'median']:.2f}",
        f"   - Non-survivors: mean fare = ${fare_tbl.loc[0, 'mean']:.2f}, "
        f"median fare = ${fare_tbl.loc[0, 'median']:.2f}",
        "",
        "4. SURVIVAL BY CLASS AND GENDER",
        stats["by_pclass_sex"].to_string(index=False),
        "",
        "5. NOTE ON CORRELATION VS. CAUSATION",
        "   Observed associations (such as higher fare correlating with survival) reflect",
        "   historical evacuation priorities ('women and children first') and cabin/deck",
        "   proximity to lifeboats rather than fare directly causing survival.",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_pipeline(project_root: str | Path | None = None) -> dict[str, Any]:
    """Execute the full end-to-end Titanic EDA pipeline."""
    root = Path(project_root) if project_root is not None else get_project_root()
    outputs_dir = root / "outputs"
    figures_dir = outputs_dir / "figures"

    df_raw, source = load_titanic_data(root / "data" / "titanic.csv")
    inspection = inspect_dataset(df_raw)
    df_clean = clean_titanic_data(df_raw)
    stats = compute_survival_statistics(df_clean)

    cleaned_csv_path = save_cleaned_data(df_clean, outputs_dir / "cleaned_titanic.csv")
    chart_paths = generate_charts(df_clean, figures_dir, show=False)
    summary_path = generate_summary_report(
        stats, inspection, outputs_dir / "analysis_summary.txt"
    )

    return {
        "source": source,
        "inspection": inspection,
        "stats": stats,
        "cleaned_csv": cleaned_csv_path,
        "charts": chart_paths,
        "summary_txt": summary_path,
    }


if __name__ == "__main__":
    results = run_pipeline()
    print(f"Data loaded from: {results['source']}")
    print(f"Cleaned CSV saved to: {results['cleaned_csv']}")
    print(f"Summary report saved to: {results['summary_txt']}")
    print(f"Generated {len(results['charts'])} charts in outputs/figures/")
