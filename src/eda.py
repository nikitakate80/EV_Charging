"""Exploratory plots and summary tables generated from cleaned records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_eda(data, folder):
    plt.style.use("seaborn-v0_8-whitegrid")
    color = "#16866d"
    summary = (
        data.groupby("Location")
        .agg(
            Sessions=("Demand", "size"),
            TotalDemand=("Demand", "sum"),
            MeanDemand=("Demand", "mean"),
        )
        .sort_values("TotalDemand", ascending=False)
    )
    summary.to_csv(folder / "location_summary.csv")
    daily = (
        data.groupby("Date")["Demand"]
        .agg(["sum", "size", "mean"])
        .rename(
            columns={"sum": "TotalDemand", "size": "Sessions", "mean": "MeanDemand"}
        )
    )
    daily.to_csv(folder / "daily_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    axes[0, 0].hist(data["Demand"], bins=50, color=color)
    axes[0, 0].set(
        title="Demand distribution", xlabel="Demand (source units)", ylabel="Sessions"
    )
    summary["TotalDemand"].sort_values().plot.barh(ax=axes[0, 1], color=color)
    axes[0, 1].set(
        title="Total demand by location", xlabel="Demand (source units)", ylabel=""
    )
    data.groupby("Hour")["Demand"].mean().plot(ax=axes[1, 0], color=color, marker="o")
    axes[1, 0].set(
        title="Mean session demand by start hour", xlabel="Hour", ylabel="Mean demand"
    )
    daily["TotalDemand"].plot(ax=axes[1, 1], color=color, alpha=0.6)
    daily["TotalDemand"].rolling(7).mean().plot(
        ax=axes[1, 1], color="#152e42", label="7-day average"
    )
    axes[1, 1].set(title="Daily aggregate demand", xlabel="Date", ylabel="Demand")
    axes[1, 1].legend()
    fig.savefig(folder / "eda_summary.png", dpi=150)
    plt.close(fig)
    correlation = data[["Demand", "Duration", "Hour", "DayOfWeek", "Month"]].corr()
    correlation.to_csv(folder / "correlation.csv")
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(correlation)), correlation.columns)
    for i in range(len(correlation)):
        for j in range(len(correlation)):
            ax.text(j, i, f"{correlation.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.savefig(folder / "correlation.png", dpi=150)
    plt.close(fig)
