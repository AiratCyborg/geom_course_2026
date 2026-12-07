from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_tables(pumping_path: Path, wells_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pumping_test = pd.read_csv(pumping_path, sep="\t")
    wells = pd.read_csv(wells_path)
    return pumping_test, wells


def validate_tables(pumping_test: pd.DataFrame, wells: pd.DataFrame) -> None:
    assert pumping_test.shape == (13, 4), pumping_test.shape
    assert wells.shape[0] == 7, wells.shape
    assert not pumping_test.isna().any().any()
    assert not wells.isna().any().any()


def extract_arrays(pumping_test: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "time_h": pumping_test["time_h"].to_numpy(),
        "boundary_pressure_mpa": pumping_test["boundary_pressure_mpa"].to_numpy(),
        "well_pressure_mpa": pumping_test["well_pressure_mpa"].to_numpy(),
    }


def extract_well_arrays_sorted(wells: pd.DataFrame) -> dict[str, np.ndarray]:
    well_id = wells["well_id"].to_numpy()
    radius_m = wells["radius_m"].to_numpy()
    pressure = wells["pressure_mpa"].to_numpy()

    order = np.argsort(radius_m)
    return {
        "well_id": well_id[order],
        "radius_m": radius_m[order],
        "observation_pressure_mpa": pressure[order],
    }


def compute_drops(arrays: dict[str, np.ndarray],
                  wells_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "pressure_drop_mpa": arrays["boundary_pressure_mpa"] - arrays["well_pressure_mpa"],
        "observation_drop_mpa": 12.0 - wells_arrays["observation_pressure_mpa"],
    }


def _mark(ax, letter: str, title: str) -> None:
    ax.set_title(f"{letter}. {title}", loc="left", fontweight="bold")


def plot_pressure_overview(arrays: dict[str, np.ndarray],
                           wells_arrays: dict[str, np.ndarray],
                           drops: dict[str, np.ndarray],
                           output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    ax_a.plot(arrays["time_h"], arrays["boundary_pressure_mpa"],
              label="Давление на границе")
    ax_a.plot(arrays["time_h"], arrays["well_pressure_mpa"],
              label="Давление в скважине")
    ax_a.set_xlabel("Время, ч")
    ax_a.set_ylabel("Давление, МПа")
    ax_a.legend()
    _mark(ax_a, "A", "Давление на границе и в скважине")

    sc = ax_b.scatter(wells_arrays["radius_m"],
                      wells_arrays["observation_pressure_mpa"],
                      c=wells_arrays["observation_pressure_mpa"], cmap="viridis")
    cbar = fig.colorbar(sc, ax=ax_b)
    cbar.set_label("Давление, МПа")
    ax_b.set_xlabel("Расстояние, м")
    ax_b.set_ylabel("Давление, МПа")
    _mark(ax_b, "B", "Давление в наблюдательных скважинах")

    ax_c.bar(wells_arrays["well_id"], drops["observation_drop_mpa"])
    ax_c.set_xlabel("Скважина (well_id)")
    ax_c.set_ylabel("Падение давления, МПа")
    _mark(ax_c, "C", "Падение давления по скважинам")

    ax_d.boxplot([arrays["boundary_pressure_mpa"], arrays["well_pressure_mpa"]],
                 tick_labels=["Граница", "Скважина"])
    ax_d.set_xlabel("Набор данных")
    ax_d.set_ylabel("Давление, МПа")
    _mark(ax_d, "D", "Сравнение наборов давлений")

    fig.savefig(output_dir / "pressure_overview.png", bbox_inches="tight")
    fig.savefig(output_dir / "pressure_overview.svg", bbox_inches="tight")
    plt.close(fig)


def plot_distributions(arrays: dict[str, np.ndarray], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    data = [arrays["boundary_pressure_mpa"], arrays["well_pressure_mpa"]]
    names = ["Граница", "Скважина"]

    fig, (ax_box, ax_violin) = plt.subplots(
        1, 2, figsize=(12, 8), constrained_layout=True,
    )

    ax_box.boxplot(data, tick_labels=names)
    ax_box.set_xlabel("Набор данных")
    ax_box.set_ylabel("Давление, МПа")
    _mark(ax_box, "A", "Диаграмма размаха (boxplot)")

    ax_violin.violinplot(data, showmeans=True)
    ax_violin.set_xticks([1, 2], names)
    ax_violin.set_xlabel("Набор данных")
    ax_violin.set_ylabel("Давление, МПа")
    _mark(ax_violin, "B", "Скрипичная диаграмма (violin plot)")

    fig.savefig(output_dir / "distributions.png", bbox_inches="tight")
    fig.savefig(output_dir / "distributions.svg", bbox_inches="tight")
    plt.close(fig)