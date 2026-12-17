"""Stage 2: Exploratory Data Analysis (EDA) for Credit Card Fraud Detection."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the ULB credit card fraud dataset."""
    return pd.read_csv(path)


def print_descriptive_stats(df: pd.DataFrame) -> None:
    """Print overall and class-wise descriptive statistics."""
    print("=" * 70)
    print("1. DESCRIPTIVE STATISTICS: Time & Amount (Overall)")
    print("=" * 70)
    print(df[["Time", "Amount"]].describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).round(4))

    print("\n" + "=" * 70)
    print("2. AMOUNT BY CLASS")
    print("=" * 70)
    print(df.groupby("Class")["Amount"].describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).round(4))
    print(f"\nZero-amount transactions (Class=0): {(df[df['Class'] == 0]['Amount'] == 0).sum():,}")
    print(f"Zero-amount transactions (Class=1): {(df[df['Class'] == 1]['Amount'] == 0).sum():,}")
    print(f"Amount skewness overall: {df['Amount'].skew():.4f}")

    print("\n" + "=" * 70)
    print("3. TIME SUMMARY")
    print("=" * 70)
    max_time = df["Time"].max()
    print(f"Min Time: {df['Time'].min():.1f} s | Max Time: {max_time:.1f} s ({max_time / 3600:.2f} hours)")
    print(df.groupby("Class")["Time"].describe().round(2))


def analyze_correlations_and_features(df: pd.DataFrame) -> pd.Series:
    """Compute feature correlations with Class and class-wise separation."""
    corr_with_class = df.corr(numeric_only=True)["Class"].drop("Class")
    corr_sorted = corr_with_class.reindex(corr_with_class.abs().sort_values(ascending=False).index)

    print("\n" + "=" * 70)
    print("4. TOP 12 FEATURES CORRELATED WITH CLASS (Pearson r)")
    print("=" * 70)
    for feat, val in corr_sorted.head(12).items():
        print(f"  {feat:>6s}: {val:+.4f}")

    v_cols = [f"V{i}" for i in range(1, 29)]
    v_stats = df[v_cols].agg(["mean", "std", "min", "max"]).T
    print("\n" + "=" * 70)
    print("5. PCA FEATURES (V1-V28) GLOBAL RANGE SUMMARY")
    print("=" * 70)
    print(f"Mean range across V1-V28: [{v_stats['mean'].min():.4e}, {v_stats['mean'].max():.4e}]")
    print(f"Std range across V1-V28:  [{v_stats['std'].min():.4f}, {v_stats['std'].max():.4f}]")
    print(f"Min/Max observed across V1-V28: [{v_stats['min'].min():.2f}, {v_stats['max'].max():.2f}]")

    print("\nTop 6 features class-wise mean & std:")
    top6 = corr_sorted.head(6).index.tolist()
    for feat in top6:
        g = df.groupby("Class")[feat].agg(["mean", "median", "std"])
        print(f"\n  Feature {feat}:")
        print(g.round(4).to_string())

    return corr_sorted


def analyze_data_quality(df: pd.DataFrame) -> None:
    """Inspect missing values, exact duplicates, and potential label conflicts."""
    print("\n" + "=" * 70)
    print("6. DATA QUALITY & DUPLICATE ANALYSIS")
    print("=" * 70)
    print(f"Missing values: {df.isnull().sum().sum()}")
    feature_cols = [c for c in df.columns if c != "Class"]

    exact_dups = df.duplicated(keep="first")
    all_dups = df.duplicated(keep=False)
    feat_dups = df.duplicated(subset=feature_cols, keep=False)

    print(f"Exact duplicate rows (keep='first'): {exact_dups.sum():,}")
    print(f"Total rows involved in exact duplicates (keep=False): {all_dups.sum():,}")
    print("Exact duplicate counts by Class (keep='first'):")
    print(df.loc[exact_dups, "Class"].value_counts().sort_index().to_dict())

    # Check if any feature-identical rows have conflicting Class labels
    conflicting = (
        df[feat_dups]
        .groupby(feature_cols)["Class"]
        .nunique()
    )
    n_conflicts = (conflicting > 1).sum()
    print(f"Feature-identical groups with conflicting Class labels: {n_conflicts}")


def generate_figures(df: pd.DataFrame, corr_sorted: pd.Series) -> None:
    """Generate and save Stage 2 EDA figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    colors = ["#2b6cb0", "#c53030"]

    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55)
    axes[0].set_title("Transaction Class Distribution (Linear Scale)")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 4000,
            f"{val:,}\n({val / len(df) * 100:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, counts.max() * 1.16)

    bars_log = axes[1].bar(labels, counts.values, color=colors, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_title("Transaction Class Distribution (Log Scale)")
    axes[1].set_ylabel("Number of Transactions (Log)")
    for bar, val in zip(bars_log, counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.25,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylim(1, counts.max() * 3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    legit_log_amt = np.log1p(df.loc[df["Class"] == 0, "Amount"])
    fraud_log_amt = np.log1p(df.loc[df["Class"] == 1, "Amount"])

    sns.kdeplot(legit_log_amt, ax=axes[0], label="Legitimate (0)", color="#2b6cb0", fill=True, alpha=0.25)
    sns.kdeplot(fraud_log_amt, ax=axes[0], label="Fraudulent (1)", color="#c53030", fill=True, alpha=0.25)
    axes[0].set_title("Log-Transformed Amount Distribution by Class")
    axes[0].set_xlabel("log(1 + Amount)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(
        data=df,
        x="Class",
        y="Amount",
        hue="Class",
        palette={0: "#2b6cb0", 1: "#c53030"},
        legend=False,
        ax=axes[1],
        showfliers=False,
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Legitimate (0)", "Fraudulent (1)"])
    axes[1].set_title("Transaction Amount by Class (Outliers Hidden)")
    axes[1].set_ylabel("Amount (EUR)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_amount_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Time distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    hours_total = df["Time"] / 3600.0
    hour_of_day = (df["Time"] // 3600).astype(int) % 24

    sns.kdeplot(hours_total[df["Class"] == 0], ax=axes[0], label="Legitimate (0)", color="#2b6cb0", fill=True, alpha=0.25)
    sns.kdeplot(hours_total[df["Class"] == 1], ax=axes[0], label="Fraudulent (1)", color="#c53030", fill=True, alpha=0.25)
    axes[0].set_title("Transaction Density Over 48-Hour Window")
    axes[0].set_xlabel("Elapsed Time (Hours)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    hourly_df = pd.DataFrame({"hour": hour_of_day, "Class": df["Class"]})
    hourly_fraud_rate = hourly_df.groupby("hour")["Class"].mean() * 100
    axes[1].plot(hourly_fraud_rate.index, hourly_fraud_rate.values, marker="o", color="#c53030")
    axes[1].set_title("Fraud Rate (%) by Hour of Day (Time mod 24h)")
    axes[1].set_xlabel("Hour (0-23)")
    axes[1].set_ylabel("Fraud Percentage (%)")
    axes[1].set_xticks(range(0, 24, 2))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_time_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Correlation analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top12_corr = corr_sorted.head(12).sort_values()
    bar_colors = ["#c53030" if v < 0 else "#2b6cb0" for v in top12_corr.values]
    axes[0].barh(top12_corr.index, top12_corr.values, color=bar_colors)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Top 12 Features Correlated with Class")
    axes[0].set_xlabel("Pearson Correlation with Class")

    selected_cols = corr_sorted.head(8).index.tolist() + ["Amount", "Time", "Class"]
    corr_matrix = df[selected_cols].corr(numeric_only=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=axes[1],
        annot_kws={"size": 8},
    )
    axes[1].set_title("Correlation Matrix (Top Features, Amount, Time, Class)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_correlation_analysis.png", dpi=150)
    plt.close(fig)

    # 5. Top 6 PCA features by Class
    top6 = corr_sorted.head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.flat, top6):
        sns.kdeplot(
            df.loc[df["Class"] == 0, feat],
            ax=ax,
            label="Legitimate (0)",
            color="#2b6cb0",
            fill=True,
            alpha=0.25,
        )
        sns.kdeplot(
            df.loc[df["Class"] == 1, feat],
            ax=ax,
            label="Fraudulent (1)",
            color="#c53030",
            fill=True,
            alpha=0.25,
        )
        ax.set_title(f"{feat} Distribution by Class (r={corr_sorted[feat]:+.3f})")
        ax.set_xlim(-15, 15)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_top_pca_features_by_class.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved 5 EDA figures to: {FIG_DIR}")


def main() -> None:
    df = load_data()
    print_descriptive_stats(df)
    corr_sorted = analyze_correlations_and_features(df)
    analyze_data_quality(df)
    generate_figures(df, corr_sorted)


if __name__ == "__main__":
    main()
