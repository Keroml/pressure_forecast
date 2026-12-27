import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.data import checked_csv, fill_targets, ART, CFG, Y, course
from src.formatting import csv_bytes, forecast_csv
from src.model import fit, forecast, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=CFG["data"])
    parser.add_argument("--calendar", action="store_true", help="Использовать календарные ряды из архива проекта")
    args = parser.parse_args()
    rows = []
    for ks in CFG["objects"]:
        frame = checked_csv(ART / f"{ks}_calendar.csv") if args.calendar else course(args.data, ks)
        if not args.calendar:
            frame.to_csv(ART / f"{ks}_calendar.csv")
        print(ks, frame.shape, list(frame), flush=True)
        fit(frame.loc[:"2023-10-31"], ks, validation=frame.loc["2023-11"])
        for period in ["2023-11", "2023-12"]:
            actual = fill_targets(frame.loc[period, Y])
            dates = pd.date_range(period + "-01", periods=pd.Period(period).days_in_month, freq="D")
            pred = predict(frame, ks, dates - pd.Timedelta(hours=1))
            actual = actual.reindex(pred.index)
            err = ((pred - actual) / actual).abs().mean() * 100
            if err.isna().any():
                raise ValueError(f"Нет факта для {ks} за {period}")
            naive = frame[Y].shift(24).reindex(actual.index)
            baseline = ((naive - actual) / actual).abs().mean() * 100
            rows.append(dict(ks=ks, period=period, **err.to_dict(),
                             naive_in=baseline.P_in, naive_out=baseline.P_out,
                             paired_in=int((naive.P_in.notna() & actual.P_in.notna()).sum()),
                             paired_out=int((naive.P_out.notna() & actual.P_out.notna()).sum()),
                             n_in=actual.P_in.count(), n_out=actual.P_out.count()))
            actual.join(pred.add_suffix("_forecast")).to_csv(ART / f"{ks}_{period}.csv")
        demo = ART / f"{ks}_history.csv"
        frame.loc[:"2023-11-30"].tail(169).to_csv(demo)
        _, output, elapsed = forecast(demo, ks)
        print(rows[-2:], "seconds", elapsed, flush=True)
        (ART / f"{ks}_forecast.csv").write_bytes(forecast_csv(output))
        (ART / f"{ks}_example.csv").write_bytes(csv_bytes(frame.loc[:"2023-11-30"].tail(169)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ART / "metrics.csv", index=False)
    means = metrics.groupby("period")[Y].mean()
    score = means.loc["2023-12"].mean()
    print(means, "December MAPE %", score, "pass", score <= 10)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Проверьте файлы и configs/settings.json: {error}")


