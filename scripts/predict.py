import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CFG
from src.formatting import forecast_csv, table
from src.model import forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", choices=CFG["objects"], required=True)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", default=Path("forecast.csv"), type=Path)
    args = parser.parse_args()
    if args.csv.resolve() == args.out.resolve():
        parser.error("Укажите другой файл для результата")
    _, pred, seconds = forecast(args.csv, args.ks)
    args.out.write_bytes(forecast_csv(pred))
    print(table(pred).to_string(index=False), f"\n{seconds:.3f} с -> {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))

