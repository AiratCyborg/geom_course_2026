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

    # well_id в viz_data.npz хранится как объектный массив,
    # поэтому для field_data.npz приводим его к строковому Unicode-массиву,
    # чтобы файл читался с allow_pickle=False.
    well_id = np.asarray(field["well_id"])
    if well_id.dtype == object:
        well_id = well_id.astype(str)

    np.savez(
        out_path,
        time_h=field["time_h"],
        radius_m=field["radius_m"],
        well_id=well_id,
        pressure_field=field["pressure_field"],
        contour_levels=levels,
        vmin=np.float64(vmin),
        vmax=np.float64(vmax),
    )

    with np.load(out_path, allow_pickle=False) as data:
        assert set(data.files) == {
            "time_h", "radius_m", "well_id",
            "pressure_field", "contour_levels",
            "vmin", "vmax",
        }
        assert data["pressure_field"].shape == (13, 7)
        assert data["contour_levels"].shape == (9,)
        assert data["well_id"].shape == (7,)
        assert data["well_id"].dtype != object
        assert np.all(np.diff(data["radius_m"]) > 0)
        assert np.allclose(data["contour_levels"][0], vmin)
        assert np.allclose(data["contour_levels"][-1], vmax)
        assert np.allclose(float(data["vmin"]), vmin)
        assert np.allclose(float(data["vmax"]), vmax)


def main() -> None:
    data = load_viz_data(ROOT / "homeworks/hw03/viz_data.npz")
    field = build_pressure_field(data)

    figures_dir = ROOT / "figures/hw04"
    plot_pressure_maps(field, figures_dir)
    plot_pressure_isolines(field, figures_dir)

    save_field_npz(ROOT / "homeworks/hw04/field_data.npz", field)


if __name__ == "__main__":
    main()