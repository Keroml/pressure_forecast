LABELS = {"DateTime": "Время", "P_in": "Входное давление", "P_out": "Выходное давление"}


def table(frame):
    return frame[["P_in", "P_out"]].rename_axis("DateTime").reset_index().rename(columns=LABELS)


def csv_bytes(frame):
    return table(frame).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def forecast_csv(frame):
    # Excel may hide hours when it automatically interprets an ISO date.
    result = table(frame)
    result["Время"] = result["Время"].dt.strftime("%H:%M")
    return result.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
