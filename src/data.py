import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/settings.json").read_text(encoding="utf8"))
ART = ROOT / CFG["artifacts"]
Y = ["P_in", "P_out"]
DISCRETE = ["GPAinwork", "Schema1", "Schema2"]
AUX = ["T_in", "T_out", "Tnv", *DISCRETE]


def read(source):
    if str(getattr(source, "name", source)).lower().endswith(".xlsx"):
        return pd.read_excel(source)
    try:
        return pd.read_csv(source, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, sep=None, engine="python", encoding="cp1251")


def clean(df, date="DateTime"):
    if date not in df:
        raise ValueError(f"Нет столбца {date}")
    df = df.set_index(date).copy()
    df.index = pd.to_datetime(df.index, errors="raise")
    if df.empty or df.index.hasnans or (df.index != df.index.floor("h")).any():
        raise ValueError("Нужны данные с отметками на начало часа")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for c in df:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False),
                              errors="coerce")
        if c in Y + ["P_Fact"]:
            df[c] = df[c].replace(0, float("nan"))
    return df.rename_axis("DateTime")


def select_train(df):
    train = df.loc["2021-01-01":"2023-10-31"]
    if train.empty:
        raise ValueError("Нет данных за обучающий период")
    return df.loc[:, train.isna().mean() <= .30]


def course(folder, ks):
    folder = Path(folder).expanduser()
    parts = []
    for c in Y:
        path = folder / CFG["fact_file"].format(target=c)
        raw = read(path)
        fact = clean(raw.loc[raw.Object == CFG["objects"][ks], ["Data", "P_Fact"]], "Data")
        parts.append(fact.P_Fact.rename(c))
    data = select_train(pd.concat(parts, axis=1).sort_index().asfreq("h"))
    if not set(Y) <= set(data):
        raise ValueError(f"КС-{ks}: более 30% пропусков в давлении")
    station = clean(read(folder / CFG["station_file"].format(ks=ks)))
    aux = select_train(station.filter(items=AUX).asfreq("2h"))
    data = data.join(aux)
    for spec in CFG["external"].get(ks, []):
        frame = clean(read(folder / spec["file"]), spec["date"])
        col = spec["column"]
        frame = select_train(frame[[col]].asfreq(spec["freq"]))
        data = data.join(frame.rename(columns={col: spec["name"]}))
    return data.loc["2021":"2023"]


def checked_csv(source):
    from .formatting import LABELS
    frame = read(source).rename(columns={v: k for k, v in LABELS.items()})
    if not frame.columns.is_unique or not {"DateTime", *Y} <= set(frame):
        raise ValueError("Нужны уникальные столбцы DateTime, P_in и P_out.")
    times = pd.to_datetime(frame.DateTime, errors="coerce")
    if times.isna().any() or not times.is_monotonic_increasing or times.dt.tz is not None:
        raise ValueError("Проверьте даты и порядок строк от ранних к поздним без часового пояса.")
    for name in frame.columns.drop("DateTime"):
        values = frame[name].dropna().astype(str).str.strip().str.replace(",", ".", regex=False)
        if not values.empty and not pd.to_numeric(values[values != ""], errors="coerce").abs().lt(float("inf")).all():
            raise ValueError(f"В столбце {name} есть некорректное число.")
    return clean(frame)


def fill_targets(frame):
    """Интерполяция целых внутренних пропусков длиной 1–3 часа."""
    result = frame.copy()
    for col in Y:
        if col not in frame:
            continue
        s = frame[col]
        missing = s.isna()
        length = missing.groupby(s.notna().cumsum()).transform("sum")
        result[col] = s.interpolate(limit_area="inside").mask(length > 3)
    return result
