import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from .formatting import LABELS
from .data import checked_csv, fill_targets, ART, CFG, DISCRETE, Y, clean, read


def features(history, origins):
    """One row per origin and horizon, all windows end at the origin."""
    history = history.asfreq("h")
    pos = history.index.get_indexer(origins)
    if (pos < 168).any():
        raise ValueError("Нужно минимум 169 часов истории до момента прогноза включительно")
    idx = pos[:, None] + np.arange(-168, 1)
    cols = {}
    for c in history:
        window = pd.DataFrame(history[c].to_numpy(dtype=float)[idx].T)
        if c in Y:
            valid = window.notna()
            pos_grid = pd.DataFrame(np.broadcast_to(np.arange(len(window))[:, None], window.shape))
            known = pos_grid.where(valid)
            gap = known.bfill() - known.ffill() - 1
            filled = window.interpolate(limit_area="inside").mask(gap > 3)
        else:
            filled = window.ffill() if c in DISCRETE else window.interpolate()
        cols[c] = filled.iloc[-1].to_numpy()
        if c in Y:
            for lag in [*range(1, 49), 168]:
                cols[f"{c}_lag{lag}"] = filled.iloc[-1-lag].to_numpy()
            day = filled.tail(24)
            for op in ("mean", "min", "max", "std"):
                cols[f"{c}_{op}"] = day.agg(op).to_numpy()
        elif c not in DISCRETE:
            cols[c + "_mean"] = filled.tail(24).mean().to_numpy()
    cols["equal"] = (cols["P_in"] == cols["P_out"]).astype(int)
    horizons = np.tile(np.arange(1, 25), len(pos))
    times = origins.repeat(24) + pd.to_timedelta(horizons, unit="h")
    x = pd.DataFrame(np.repeat(pd.DataFrame(cols, dtype="float32").values, 24, axis=0),
                     columns=list(cols), index=times)
    return x.assign(h=horizons, hour=times.hour, weekday=times.day_of_week, month=times.month)


def fit(data, ks, folder=ART, params=None, validation=None):
    folder.mkdir(exist_ok=True, parents=True)
    origins = data.index[168:-24:6]
    if origins.empty:
        raise ValueError("Недостаточно часов для обучения")
    x = features(data, origins)
    params = params or CFG["model"]
    meta = dict(station=ks, inputs=list(data), features=list(x), params=params,
                start=str(data.index.min()), end=str(data.index.max()), samples={})
    targets = fill_targets(data[Y])
    if validation is not None:
        assert data.index.max() < validation.index.min()
        vx = features(pd.concat([data.tail(169), validation]),
                      validation.index[::24] - pd.Timedelta(hours=1))
        vy = fill_targets(validation[Y])
    meta["trees"] = {}
    for c in Y:
        y = targets[c].reindex(x.index).to_numpy()
        valid = np.isfinite(y) & x[c].notna().to_numpy()
        kwargs = {}
        if validation is not None:
            yy = vy[c].reindex(vx.index).to_numpy()
            ok = np.isfinite(yy) & vx[c].notna().to_numpy()
            kwargs = dict(eval_set=[(vx.loc[ok], yy[ok] - vx.loc[ok,c].values)],
                          eval_metric="l1", callbacks=[lgb.early_stopping(12, first_metric_only=True, verbose=False)])
        model = lgb.LGBMRegressor(**params).fit(x.loc[valid], y[valid] - x.loc[valid, c].values, **kwargs)
        meta["trees"][c] = model.booster_.current_iteration()
        (folder / f"{ks}_{c}.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
        meta["samples"][c] = int(valid.sum())
    (folder / f"{ks}.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


def predict(data, ks, origins, folder=ART):
    path = folder / f"{ks}.json"
    if not path.exists():
        raise ValueError(f"Нет модели КС-{ks}. Запустите scripts/train.py")
    meta = json.loads(path.read_text(encoding="utf8"))
    x = features(data.reindex(columns=meta["inputs"]), origins)[meta["features"]]
    result = {}
    for c in Y:
        model = lgb.Booster(model_str=(folder / f"{ks}_{c}.txt").read_text(encoding="utf-8"))
        result[c] = x[c].values + model.predict(x, num_threads=2)
    return pd.DataFrame(result, index=x.index.rename("DateTime"))


def forecast(source, ks, folder=ART):
    start = perf_counter()
    history = checked_csv(source)
    if not set(Y) <= set(history):
        raise ValueError("Нужны столбцы «Входное давление» и «Выходное давление»")
    history = history.loc[history.index[-1] - pd.Timedelta(hours=168):].asfreq("h")
    if history[Y].isna().mean().max() > .30:
        raise ValueError("Слишком много пропусков давления за последние 169 часов")
    if history[Y].iloc[-1].isna().any():
        raise ValueError("Нужны оба давления за последний час.")
    pred = predict(history, ks, history.index[-1:], folder)
    return history[Y], pred, perf_counter() - start

