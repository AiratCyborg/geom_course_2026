import pandas as pd

from pathlib import Path

from plot_utils import plot_pressure_over_time, plot_pressure_by_radius


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    pumping_path = ROOT / "data/raw/hw01/pumping_test.txt"
    wells_path = ROOT / "data/processed/hw01/wells_clean.csv"

    figures_dir = ROOT / "figures/hw02"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pumping_test = pd.read_csv(pumping_path, sep="\t")
    wells_clean = pd.read_csv(wells_path)

    wells_sorted = wells_clean.sort_values("radius_m")
    assert (wells_sorted["radius_m"] > 0).all()

    plot_pressure_over_time(pumping_test, figures_dir)
    plot_pressure_by_radius(wells_sorted, figures_dir)

    assert (figures_dir / "pressure_over_time.png").exists()
    assert (figures_dir / "pressure_over_time.svg").exists()
    assert (figures_dir / "pressure_by_radius.png").exists()
    assert (figures_dir / "pressure_by_radius.svg").exists()

    print("Figures saved to", figures_dir)


if __name__ == "__main__":
    main()