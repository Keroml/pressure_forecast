from io import BytesIO

import pandas as pd
import streamlit as st

from src.data import checked_csv, ART, CFG, Y, clean, read
from src.model import forecast

from interface import heading

heading("Прогноз давления на сутки", "Выберите станцию и дату или загрузите CSV.", 3)

left, right = st.columns([1, 1])
ks = left.selectbox("КС", list(CFG["objects"]), format_func=lambda k: f"КС-{k}")
upload = right.file_uploader("История КС в CSV", type="csv")
try:
    source = BytesIO(upload.getvalue()) if upload is not None else ART / f"{ks}_calendar.csv"
    data = checked_csv(source) if upload is not None else clean(read(source))
    if not set(Y) <= set(data):
        raise ValueError("Нужны столбцы «Входное давление» и «Выходное давление».")
except (OSError, KeyError, ValueError) as error:
    st.error(f"Проверьте историю измерений. {error}")
    st.stop()

hour = pd.Timedelta(hours=1)
if upload is None:
    first = (data.index.min() + 169 * hour).ceil("D")
    last = (data.index.max() + hour).floor("D")
    if first > last:
        st.warning("Недостаточно данных для прогноза на сутки.")
        st.stop()
    default = min(last, max(first, pd.Timestamp("2023-12-01")))
    selected = st.date_input("Дата прогноза", value=default.date(), min_value=first.date(),
                             max_value=last.date(), format="DD.MM.YYYY")
    if selected is None:
        st.stop()
    start = pd.Timestamp(selected)
else:
    start = data.index.max() + hour
    st.metric("Начало прогноза", start.strftime("%d.%m %H:%M"))
end = start - hour
window = data.loc[start - 169 * hour:end]
if window.empty or window.index[-1] != end or window.index[0] != start - 169 * hour:
    st.warning("Нет отметок на границах 169-часового окна. Выберите другую дату или дополните историю.")
    st.stop()
if st.button("Сделать прогноз", type="primary"):
    try:
        _, pred, elapsed = forecast(BytesIO(window.to_csv().encode("utf-8")), ks)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Проверьте CSV и наличие обученных моделей. {error}")
        st.stop()
    observed = data[Y].reindex(pred.index)
    result = pd.DataFrame({
        "Время": pred.index.strftime("%H:%M"),
        "Входное давление": pred["P_in"],
        "Фактическое входное давление": observed["P_in"],
        "Выходное давление": pred["P_out"],
        "Фактическое выходное давление": observed["P_out"],
    }).reset_index(drop=True)
    st.subheader(f"КС-{ks} · {start:%d.%m.%Y %H:%M} — {pred.index[-1]:%d.%m.%Y %H:%M}")
    st.caption(f"Расчёт за {elapsed:.3f} с")
    if observed.isna().any().any():
        st.info("Факт доступен не за все часы. Пропущенные измерения не заменяются прогнозом."
                if observed.notna().any().any() else
                "За следующие сутки нет измерений.")
    st.dataframe(result.round(3), hide_index=True, height=410, width="stretch")
    payload = pred[Y].to_csv(index_label="DateTime", sep=";", decimal=",").encode("utf-8-sig")
    st.download_button("Скачать CSV", payload, f"KS{ks}_forecast_{start:%Y-%m-%d_%H}.csv",
                       "text/csv", on_click="ignore")