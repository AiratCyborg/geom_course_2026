import sys
import numpy
import pandas
import matplotlib


def main() -> None:
    print(f"Python:     {sys.version.split()[0]}")
    print(f"NumPy:      {numpy.__version__}")
    print(f"Pandas:     {pandas.__version__}")
    print(f"Matplotlib: {matplotlib.__version__}")


if __name__ == "__main__":
    main()