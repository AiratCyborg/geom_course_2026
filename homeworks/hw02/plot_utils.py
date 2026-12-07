import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path


def find_min_pressure(table: pd.DataFrame) -> tuple:
    min_index = table["well_pressure_mpa"].idxmin()
    min_time = table.loc[min_index, "time_h"]
    min_pressure = table.loc[min_index, "well_pressure_mpa"]
    return min_time, min_pressure


def plot_pressure_over_time(table: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    t = table["time_h"]
    b = table["boundary_pressure_mpa"]
    w = table["well_pressure_mpa"]

    ax.plot(t, b, color="tab:blue", marker="o", markersize=5,
            linewidth=1.5, label="Давление на границе")
    ax.plot(t, w, color="tab:red", marker="s", markersize=5,
            linewidth=1.5, label="Давление в скважине")

    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Давление, МПа")
    ax.set_title("Изменение давления во времени")

    ax.grid(True, alpha=0.3)
    ax.legend()

    min_time, min_pressure = find_min_pressure(table)
    ax.annotate(
        f"{min_pressure:.2f} МПа",
        xy=(min_time, min_pressure),
        xytext=(20, 20),
        textcoords="offset points",
        fontsize=9,
        color="black",
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
    )

    fig.tight_layout()
    fig.savefig(output_dir / "pressure_over_time.png",
                dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_over_time.svg",
                bbox_inches="tight")
    plt.close(fig)


def plot_pressure_by_radius(table: pd.DataFrame, output_dir: Path) -> None:
    assert (table["radius_m"] > 0).all()

    fig, ax = plt.subplots(figsize=(8, 5))

    x = table["radius_m"]
    y = table["pressure_mpa"]

    ax.plot(x, y, linestyle="none", marker="o", markersize=7,
            color="tab:green")

    ax.set_xscale("log")

    ax.set_xlabel("Расстояние, м")
    ax.set_ylabel("Давление, МПа")
    ax.set_title("Давление в наблюдательных скважинах")

    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "pressure_by_radius.png",
                dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_by_radius.svg",
                bbox_inches="tight")
    plt.close(fig)