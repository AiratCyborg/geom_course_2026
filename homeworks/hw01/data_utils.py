import numpy as np
import pandas as pd

from pathlib import Path


class Relative_Path:
    ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, relative_path: str) -> None:
        self.path = self.ROOT / relative_path.lstrip("/")

    def __str__(self) -> str:
        return str(self.path)

    def __fspath__(self) -> str:
        return str(self.path)


class DatasetInfo:
    def __init__(self, name, table):
        self.name = name
        self.rows, self.columns = table.shape

    def describe(self):
        return f"{self.name}: {self.rows} строк, {self.columns} столбцов"


def read_wells(path) -> pd.DataFrame:
    return pd.read_csv(path)


def read_layers(path) -> pd.DataFrame:
    return pd.read_excel(path)


def read_pumping_test(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def print_table_info(name: str, table: pd.DataFrame) -> None:
    print(f"--- {name} ---")
    print("shape:  ", table.shape)
    print("columns:", list(table.columns))
    print("dtypes:\n", table.dtypes)
    print("head:\n", table.head())
    print()


def check_shapes(wells_raw, layers, pumping_test, wells_clean) -> None:
    assert wells_raw.shape == (8, 8), wells_raw.shape
    assert layers.shape == (4, 8), layers.shape
    assert pumping_test.shape == (13, 4), pumping_test.shape
    assert len(wells_clean) == 7, len(wells_clean)


def check_wells_conditions(wells_clean, layers) -> None:
    assert (wells_clean["radius_m"] > 0).all()
    assert (layers["thickness_m"] > 0).all()
    assert layers["porosity_fraction"].between(0, 1).all()


def check_x_y(wells_clean) -> None:
    theta_rad = wells_clean["azimuth_deg"] * np.pi / 180
    x_check = wells_clean["radius_m"] * np.cos(theta_rad)
    y_check = wells_clean["radius_m"] * np.sin(theta_rad)

    assert np.allclose(wells_clean["x_m"], x_check, atol=0.02), "x mismatch"
    assert np.allclose(wells_clean["y_m"], y_check, atol=0.02), "y mismatch"


def check_decay(decay: np.ndarray) -> None:
    assert np.isclose(decay[0], 1.0, atol=1e-6), decay[0]
    assert np.all(np.diff(decay) < 0), "decay не убывает"


def add_pressure_columns(wells_clean: pd.DataFrame) -> pd.DataFrame:
    wells_clean = wells_clean.copy()
    wells_clean["pressure_pa"] = wells_clean["pressure_mpa"] * 1_000_000
    wells_clean["pressure_difference_mpa"] = 12 - wells_clean["pressure_mpa"]
    wells_clean["relative_change_percent"] = (
        wells_clean["pressure_difference_mpa"] / 12 * 100
    )
    wells_clean["log_radius"] = np.log(wells_clean["radius_m"])
    return wells_clean


def compute_decay(pumping_test: pd.DataFrame) -> np.ndarray:
    return np.exp(-pumping_test["time_h"].to_numpy() / 36)


def build_summary(wells_clean: pd.DataFrame, layers: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "pressure_mpa": wells_clean["pressure_mpa"],
        "radius_m": wells_clean["radius_m"],
        "thickness_m": layers["thickness_m"],
        "porosity_fraction": layers["porosity_fraction"],
    }
    summary = {"value": ["min", "max", "mean"]}
    for name, series in columns.items():
        summary[name] = [series.min(), series.max(), series.mean()]
    return pd.DataFrame(summary)


def choose_elems(col: pd.Series) -> None:
    arr = col.to_numpy()
    print("First:            ", arr[0])
    print("Last:             ", arr[-1])
    print("First three:      ", arr[:3])
    print("Indices 2:5:      ", arr[2:5])
    print("Every second:     ", arr[::2])
    print("Below mean:       ", arr[arr < arr.mean()])