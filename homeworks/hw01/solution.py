import numpy as np
import pandas as pd

from pathlib import Path

from data_utils import (
    Relative_Path,
    DatasetInfo,
    read_wells,
    read_layers,
    read_pumping_test,
    print_table_info,
    check_shapes,
    check_wells_conditions,
    check_x_y,
    check_decay,
    add_pressure_columns,
    compute_decay,
    build_summary,
    choose_elems,
)


def main() -> None:
    raw_dir = Relative_Path("data/raw/hw01")
    processed_dir = Path(Relative_Path("data/processed/hw01"))
    exports_dir = Path(Relative_Path("exports/hw01"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    wells_raw = read_wells(raw_dir.path / "wells.csv")
    layers = read_layers(raw_dir.path / "layers.xlsx")
    pumping_test = read_pumping_test(raw_dir.path / "pumping_test.txt")

    for name, table in (
        ("wells.csv", wells_raw),
        ("layers.xlsx", layers),
        ("pumping_test.txt", pumping_test),
    ):
        print_table_info(name, table)

    for info in (
        DatasetInfo("wells.csv", wells_raw),
        DatasetInfo("layers.xlsx", layers),
        DatasetInfo("pumping_test.txt", pumping_test),
    ):
        print(info.describe())

    print("Пропуски:\n", wells_raw.isna().sum())
    wells_clean = wells_raw.dropna(subset=["pressure_mpa"]).copy()

    check_shapes(wells_raw, layers, pumping_test, wells_clean)
    check_wells_conditions(wells_clean, layers)
    check_x_y(wells_clean)

    wells_clean = add_pressure_columns(wells_clean)

    decay = compute_decay(pumping_test)
    check_decay(decay)

    for name, series in (
        ("pressure_mpa", wells_clean["pressure_mpa"]),
        ("radius_m", wells_clean["radius_m"]),
        ("thickness_m", layers["thickness_m"]),
        ("porosity_fraction", layers["porosity_fraction"]),
    ):
        print(f"{name}: min={series.min()}, max={series.max()}, mean={series.mean()}")

    choose_elems(wells_clean["pressure_mpa"])
    print("radius > 100:\n", wells_clean[wells_clean["radius_m"] > 100])

    pressure_matrix = pumping_test[
        ["boundary_pressure_mpa", "well_pressure_mpa"]
    ].to_numpy()
    print(pressure_matrix.ndim, pressure_matrix.shape,
          pressure_matrix.size, pressure_matrix.dtype)

    experiment_1 = pressure_matrix
    experiment_2 = pressure_matrix + 0.05
    pressure_cube = np.stack([experiment_1, experiment_2], axis=0)
    assert pressure_cube.shape == (2, 13, 2)

    print(pressure_cube[0])
    print(pressure_cube[1])
    print(pressure_cube[0, 0])
    print(pressure_cube[:, :, 1])

    pressure_transposed = pressure_matrix.T
    print("transposed:", pressure_transposed.shape)

    flat = pressure_cube.reshape(-1)
    restored = flat.reshape(pressure_cube.shape)
    assert np.allclose(restored, pressure_cube)

    wells_clean.to_csv(processed_dir / "wells_clean.csv", index=False)

    summary = build_summary(wells_clean, layers)
    summary.to_excel(processed_dir / "table_summary.xlsx", index=False)

    np.save(processed_dir / "pressure_matrix.npy", pressure_matrix)
    np.savez(processed_dir / "pressure_cube.npz", pressure_cube=pressure_cube)

    with open(exports_dir / "results.txt", "w", encoding="utf-8") as f:
        f.write(f"pressure_matrix.shape = {pressure_matrix.shape}\n")
        f.write(f"pressure_cube.shape   = {pressure_cube.shape}\n")
        for name, series in (
            ("pressure_mpa", wells_clean["pressure_mpa"]),
            ("radius_m", wells_clean["radius_m"]),
            ("thickness_m", layers["thickness_m"]),
            ("porosity_fraction", layers["porosity_fraction"]),
        ):
            f.write(f"{name}: min={series.min()}, max={series.max()}, "
                    f"mean={series.mean()}\n")

    matrix_loaded = np.load(processed_dir / "pressure_matrix.npy")
    cube_loaded = np.load(processed_dir / "pressure_cube.npz")["pressure_cube"]
    assert np.allclose(matrix_loaded, pressure_matrix)
    assert np.allclose(cube_loaded, pressure_cube)
    print("Reloaded arrays match originals.")


if __name__ == "__main__":
    main()