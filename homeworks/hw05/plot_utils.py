import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path


def _load_npz_no_pickle(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_field_data(path: Path) -> dict:
    required_keys = {
        "time_h", "radius_m", "well_id",
        "pressure_field", "contour_levels",
    }

    raw = _load_npz_no_pickle(path)

    if raw["well_id"].dtype == object:
        raw["well_id"] = raw["well_id"].astype(str)

    missing = required_keys - set(raw.keys())
    assert not missing, f"нет ключей: {missing}"
    field = {key: raw[key] for key in required_keys}

    assert field["time_h"].shape == (13,)
    assert field["radius_m"].shape == (7,)
    assert field["well_id"].shape == (7,)
    assert field["pressure_field"].shape == (13, 7)
    assert field["contour_levels"].shape == (9,)
    assert np.all(np.diff(field["time_h"]) > 0)
    assert np.all(np.diff(field["radius_m"]) > 0)
    return field


def build_long_table(field: dict) -> pd.DataFrame:
    time_grid, radius_grid = np.meshgrid(
        field["time_h"], field["radius_m"], indexing="ij",
    )
    _, radius_index = np.indices(field["pressure_field"].shape)
    well_names_long = field["well_id"][radius_index.reshape(-1)]

    return pd.DataFrame({
        "time_h":       time_grid.reshape(-1),
        "radius_m":     radius_grid.reshape(-1),
        "well_id":      well_names_long,
        "pressure_mpa": field["pressure_field"].reshape(-1),
    })


def validate_long_table(table: pd.DataFrame) -> None:
    assert table.shape == (91, 4), table.shape
    assert table["time_h"].nunique() == 13
    assert table["radius_m"].nunique() == 7
    assert not table.isna().any().any()


def save_long_table(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def load_long_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    validate_long_table(table)
    return table


def check_previous_figure(path: Path) -> None:
    assert path.exists(), path
    assert path.stat().st_size > 0, path


def build_animation(field: dict, save_path: Path, fps: int = 2) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    time_h = field["time_h"]
    radius_m = field["radius_m"]
    pressure_field = field["pressure_field"]

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.set_xscale("log")
    margin = 0.1
    ax.set_ylim(pressure_field.min() - margin, pressure_field.max() + margin)
    ax.set_xlabel("Радиус, м")
    ax.set_ylabel("Давление, МПа")

    (line,) = ax.plot(radius_m, pressure_field[0], marker="o", color="C0")
    title = ax.set_title(f"Время: {time_h[0]:.2f} ч")

    def update(frame_index: int):
        y = pressure_field[frame_index]
        line.set_ydata(y)
        title.set_text(f"Время: {time_h[frame_index]:.2f} ч")
        return line, title

    anim = FuncAnimation(
        fig, update, frames=len(time_h), blit=False,
    )
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)