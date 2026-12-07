from pathlib import Path

import numpy as np

from plot_utils import (
    load_tables,
    validate_tables,
    extract_arrays,
    extract_well_arrays_sorted,
    compute_drops,
    plot_pressure_overview,
    plot_distributions,
)


ROOT = Path(__file__).resolve().parents[2]


def check_previous_figures() -> None:
    for name in ("pressure_over_time.svg", "pressure_by_radius.svg"):
        path = ROOT / "figures/hw02" / name
        assert path.exists(), path
        assert path.stat().st_size > 0, path


def save_viz_data(path: Path,
                  arrays: dict[str, np.ndarray],
                  wells_arrays: dict[str, np.ndarray],
                  drops: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays, **wells_arrays, **drops)

    with np.load(path, allow_pickle = True) as d:
        assert set(d.files) == {
            "time_h", "boundary_pressure_mpa", "well_pressure_mpa",
            "pressure_drop_mpa", "well_id", "radius_m",
            "observation_pressure_mpa", "observation_drop_mpa",
        }
        assert d["time_h"].shape == (13,)
        assert d["well_id"].shape == (7,)
        assert np.allclose(d["pressure_drop_mpa"],
                           d["boundary_pressure_mpa"] - d["well_pressure_mpa"])


def main() -> None:
    check_previous_figures()

    pumping_path = ROOT / "data/raw/hw01/pumping_test.txt"
    wells_path = ROOT / "data/processed/hw01/wells_clean.csv"

    pumping_test, wells = load_tables(pumping_path, wells_path)
    validate_tables(pumping_test, wells)

    arrays = extract_arrays(pumping_test)
    wells_arrays = extract_well_arrays_sorted(wells)
    drops = compute_drops(arrays, wells_arrays)

    figures_dir = ROOT / "figures/hw03"
    plot_pressure_overview(arrays, wells_arrays, drops, figures_dir)
    plot_distributions(arrays, figures_dir)

    save_viz_data(ROOT / "homeworks/hw03/viz_data.npz",
                  arrays, wells_arrays, drops)


if __name__ == "__main__":
    main()