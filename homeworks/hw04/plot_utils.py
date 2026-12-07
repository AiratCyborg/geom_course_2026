import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


def load_viz_data(path: Path) -> dict:
    required_keys = {
        "time_h",
        "boundary_pressure_mpa",
        "well_pressure_mpa",
        "pressure_drop_mpa",
        "well_id",
        "radius_m",
        "observation_pressure_mpa",
        "observation_drop_mpa",
    }
    with np.load(path, allow_pickle=True) as data:
        missing = required_keys - set(data.files)
        assert not missing, f"нет ключей: {missing}"
        return {key: data[key] for key in required_keys}


def build_pressure_field(data: dict) -> dict:
    time_h = data["time_h"]
    well_pressure_mpa = data["well_pressure_mpa"]
    radius_m = data["radius_m"]
    observation_pressure_mpa = data["observation_pressure_mpa"]

    assert time_h.shape == (13,)
    assert well_pressure_mpa.shape == (13,)
    assert data["well_id"].shape == (7,)
    assert radius_m.shape == (7,)
    assert observation_pressure_mpa.shape == (7,)
    assert np.all(np.diff(time_h) > 0)
    assert np.all(np.diff(radius_m) > 0)
    assert (radius_m > 0).all()

    time_component = well_pressure_mpa - well_pressure_mpa[0]
    radius_component = observation_pressure_mpa - observation_pressure_mpa[0]
    pressure_field = (
        well_pressure_mpa[0]
        + time_component[:, np.newaxis]
        + radius_component[np.newaxis, :]
    )
    assert pressure_field.shape == (13, 7)

    return {
        **data,
        "time_component": time_component,
        "radius_component": radius_component,
        "pressure_field": pressure_field,
    }


def compute_scales(pressure_field: np.ndarray) -> tuple[float, float, np.ndarray]:
    vmin = float(pressure_field.min())
    vmax = float(pressure_field.max())
    levels = np.linspace(vmin, vmax, 9)
    return vmin, vmax, levels


def _apply_axes_limits_and_scale(ax, time_h: np.ndarray, radius_m: np.ndarray) -> None:
    ax.set_xlim(time_h[0], time_h[-1])
    ax.set_ylim(radius_m[0], radius_m[-1])
    ax.set_yscale("log")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Радиус, м")


def _mark(ax, letter: str, title: str) -> None:
    ax.set_title(f"{letter}. {title}", loc="left", fontweight="bold")


def plot_pressure_maps(field: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    time_h = field["time_h"]
    radius_m = field["radius_m"]
    pressure_field = field["pressure_field"]
    field_for_plot = pressure_field.T

    vmin, vmax, levels = compute_scales(pressure_field)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14, 6), constrained_layout=True,
    )

    mesh = ax_a.pcolormesh(
        time_h, radius_m, field_for_plot,
        shading="auto", cmap="viridis",
        vmin=vmin, vmax=vmax,
        edgecolors="none",
    )
    _apply_axes_limits_and_scale(ax_a, time_h, radius_m)
    _mark(ax_a, "A", "Тепловая карта (pcolormesh)")

    ax_b.contourf(
        time_h, radius_m, field_for_plot,
        levels=levels, cmap="viridis",
        vmin=vmin, vmax=vmax,
    )
    lines = ax_b.contour(
        time_h, radius_m, field_for_plot,
        levels=levels, colors="black", linewidths=0.6,
    )
    ax_b.clabel(lines, fmt="%.2f", fontsize=7)
    _apply_axes_limits_and_scale(ax_b, time_h, radius_m)
    _mark(ax_b, "B", "Заливка по уровням + изолинии")

    cbar = fig.colorbar(mesh, ax=[ax_a, ax_b], shrink=0.9)
    cbar.set_label("Давление, МПа")

    fig.savefig(output_dir / "pressure_maps.png", bbox_inches="tight")
    fig.savefig(output_dir / "pressure_maps.svg", bbox_inches="tight")
    plt.close(fig)


def plot_pressure_isolines(field: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    time_h = field["time_h"]
    radius_m = field["radius_m"]
    field_for_plot = field["pressure_field"].T

    _, _, levels = compute_scales(field["pressure_field"])

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

    lines = ax.contour(
        time_h, radius_m, field_for_plot,
        levels=levels, cmap="viridis", linewidths=1.2,
    )
    ax.clabel(lines, fmt="%.2f", fontsize=8)
    _apply_axes_limits_and_scale(ax, time_h, radius_m)
    _mark(ax, "A", "Изолинии давления")

    fig.savefig(output_dir / "pressure_isolines.png", bbox_inches="tight")
    fig.savefig(output_dir / "pressure_isolines.svg", bbox_inches="tight")
    plt.close(fig)