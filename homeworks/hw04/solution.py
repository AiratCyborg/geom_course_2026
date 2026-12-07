from pathlib import Path

import numpy as np

from plot_utils import (
    load_viz_data,
    build_pressure_field,
    compute_scales,
    plot_pressure_maps,
    plot_pressure_isolines,
)


ROOT = Path(__file__).resolve().parents[2]


def save_field_npz(out_path: Path, field: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vmin, vmax, levels = compute_scales(field["pressure_field"])

    np.savez(
        out_path,
        time_h=field["time_h"],
        radius_m=field["radius_m"],
        well_id=field["well_id"],
        pressure_field=field["pressure_field"],
        contour_levels=levels,
    )

    with np.load(out_path, allow_pickle=False) as data:
        assert set(data.files) == {
            "time_h", "radius_m", "well_id",
            "pressure_field", "contour_levels",
        }
        assert data["pressure_field"].shape == (13, 7)
        assert data["contour_levels"].shape == (9,)
        assert np.all(np.diff(data["radius_m"]) > 0)
        assert np.allclose(data["contour_levels"][0], vmin)
        assert np.allclose(data["contour_levels"][-1], vmax)


def main() -> None:
    data = load_viz_data(ROOT / "homeworks/hw03/viz_data.npz")
    field = build_pressure_field(data)

    figures_dir = ROOT / "figures/hw04"
    plot_pressure_maps(field, figures_dir)
    plot_pressure_isolines(field, figures_dir)

    save_field_npz(ROOT / "homeworks/hw04/field_data.npz", field)


if __name__ == "__main__":
    main()