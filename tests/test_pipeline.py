from io import BytesIO

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data import ART, ROOT, Y, clean, read, select_train
from src.model import features, fit, forecast


def test_csv():
    raw = b"DateTime;P_in;P_out\n2021-01-01;3;2\n2021-01-01;0;4,2\n"
    df = clean(read(BytesIO(raw)))
    assert len(df) == 1 and np.isnan(df.P_in.iloc[0])
    assert df.P_out.iloc[0] == 4.2
    assert list(select_train(df)) == ["P_out"]


def sample():
    idx = pd.date_range("2021-01-01", periods=300, freq="h", name="DateTime")
    return pd.DataFrame({"P_in": np.arange(300.)+1, "P_out": 40.,
                         "GPAinwork": 1.}, index=idx)


def test_no_future():
    data = sample()
    data.iloc[167, 0] = np.nan
    data.iloc[168, 2] = np.nan
    origin = data.index[168:169]
    x = features(data, origin)
    assert x.iloc[0].P_in_lag1 == 168 and x.iloc[0].P_in_lag168 == 1
    assert x.iloc[0].GPAinwork == 1
    data.iloc[169:] = 9999
    pd.testing.assert_frame_equal(x, features(data, origin))


def test_save_load(tmp_path):
    df = sample()
    fit(df, "15", tmp_path, dict(n_estimators=3, random_state=42, verbosity=-1, n_jobs=1))
    path = tmp_path / "input.csv"
    df.to_csv(path)
    _, pred, _ = forecast(path, "15", tmp_path)
    assert pred.shape == (24, 2) and list(pred) == Y
    assert pred.index[0] == df.index[-1] + pd.Timedelta(hours=1)
    pd.testing.assert_frame_equal(pred, forecast(path, "15", tmp_path)[1])


def test_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.shape == (24, 5)
    assert not app.get("vega_lite_chart")
    assert [b.label for b in app.get("download_button")] == ["Скачать CSV"]

def test_archived_forecasts():
    for ks in ("15", "16", "17", "19"):
        _, result, elapsed = forecast(ART / f"{ks}_history.csv", ks)
        saved = pd.read_csv(ART / f"{ks}_2023-12.csv", index_col=0, parse_dates=True)
        np.testing.assert_allclose(result.values, saved.iloc[:24, 2:].values)
        assert elapsed <= 10

def test_russian_csv():
    from src.formatting import forecast_csv
    for ks in ("15", "16", "17", "19"):
        _, result, _ = forecast(ART / f"{ks}_example.csv", ks)
        exported = read(BytesIO(forecast_csv(result)))
        assert list(exported) == ["Время", "Входное давление", "Выходное давление"]
        assert exported.shape == (24, 3)
        assert exported["Время"].tolist() == [f"{h:02d}:00" for h in range(24)]


def test_calendar():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    for day in ("2021-01-09", "2023-10-11", "2023-11-01", "2023-12-17", "2024-01-01"):
        start = pd.Timestamp(day)
        app.date_input[0].set_value(start.date()).run()
        app.button[0].click().run()
        assert not app.exception and not app.error
        result = app.dataframe[0].value
        assert list(result["Время"]) == [f"{h:02d}:00" for h in range(24)]
        assert not any("период обучения" in msg.value for msg in app.info)
        calc = [c.value for c in app.caption if c.value.startswith("Расчёт за ")]
        assert len(calc) == 1 and calc[0].endswith(" с")
        if day.startswith(("2023-11", "2023-12")):
            saved = pd.read_csv(ART / f"15_{day[:7]}.csv", index_col=0, parse_dates=True)
            np.testing.assert_allclose(result.iloc[:, [1, 3]], saved.loc[day].iloc[:, 2:], atol=.00051)
            np.testing.assert_allclose(result.iloc[:, [2, 4]], saved.loc[day].iloc[:, :2], atol=.00051)
        if day == "2024-01-01":
            assert result.iloc[:, [2, 4]].isna().all().all()
        assert list(result) == ["Время", "Входное давление", "Фактическое входное давление",
                                "Выходное давление", "Фактическое выходное давление"]


def test_uploaded_history_ends_midday():
    source = read(ART / "15_history.csv")
    source["DateTime"] = pd.to_datetime(source["DateTime"]) + pd.Timedelta(hours=12)
    payload = source.to_csv(index=False).encode("utf-8")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.file_uploader[0].upload("history.csv", payload, "text/csv").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    result = app.dataframe[0].value
    assert len(result) == 24 and result["Время"].iloc[0] == "12:00"
    assert result.iloc[:, [2, 4]].isna().all().all()
    assert not app.get("vega_lite_chart")


def test_short_and_long_gaps():
    from src.data import fill_targets, checked_csv
    import pytest
    x = pd.DataFrame({"P_in": [1.,np.nan,np.nan,np.nan,5.,np.nan,np.nan,np.nan,np.nan,10.]})
    result = fill_targets(x)
    assert result.P_in.iloc[2] == 3.
    assert result.P_in.iloc[5:9].isna().all()
    for payload in [b"2023-01-02,1,bad", b"2023-01-02,1,2\n2023-01-01,3,4"]:
        with pytest.raises(ValueError):
            checked_csv(BytesIO(b"DateTime,P_in,P_out\n" + payload))
