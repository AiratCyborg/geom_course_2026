from pathlib import Path

from plot_utils import (
    load_field_data,
    build_long_table,
    validate_long_table,
    save_long_table,
    load_long_table,
    check_previous_figure,
    build_animation,
)


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    check_previous_figure(ROOT / "figures/hw04/pressure_maps.svg")

    field = load_field_data(ROOT / "homeworks/hw04/field_data.npz")

    table = build_long_table(field)
    validate_long_table(table)

    csv_path = ROOT / "homeworks/hw05/pressure_long.csv"
    save_long_table(table, csv_path)

    reloaded = load_long_table(csv_path)
    assert reloaded.shape == table.shape
    assert list(reloaded.columns) == list(table.columns)

    build_animation(
        field,
        ROOT / "figures/hw05/pressure_animation.gif",
        fps=2,
    )


if __name__ == "__main__":
    main()