# Руководство по развёртыванию

## Требования

Windows 10/11, Python 3.11 x64 (с Python Launcher), ОЗУ от 4 ГБ, ~1 ГБ на
диске. Исходные материалы курса (`data/Проект создание системы планирования
электропотребления на основе прогнозирования входного и выходного давления/`)
в репозиторий не входят — нужны только для первичной сборки календарных
рядов (`scripts/train.py` без `--calendar`). Готовые `artifacts/` можно
положить из архива, тогда исходники не нужны.

## Установка

В папке проекта, в терминале PyCharm (команды по одной):

`py -3.11 -m venv .venv`

`.venv\Scripts\Activate.ps1`

`python -m pip install --upgrade pip`

`pip install -r requirements-lock.txt`

Если PowerShell блокирует активацию:

`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

В PyCharm подключите интерпретатор `.venv\Scripts\python.exe`
(Settings → Python Interpreter → Add → Existing).

Проверка:

`python -c "import numpy, pandas, sklearn, lightgbm, streamlit, openpyxl, docx, pytest; print('всё установлено')"`

`python -m pip check`

`python -m pytest -q`

## Подготовка данных и сборка артефактов

Путь к исходникам задаётся в `configs/settings.json` → `data`. Ожидаемая
структура папки:

- `КС-15P_in_out.csv`, `КС-16P_in_out.csv`, `КС-17P_in_out.csv`,
  `КС-19P_in_out.csv` — станционные ряды (2-часовой шаг).
- `Автоплан давление/P_in_Plan_Fact.csv`, `P_out_Plan_Fact.csv` — факт
  давления (колонки `Object`, `Data`, `P_Fact`; `Object` = 1…4 для
  КС-15…19).

Сборка:

`python scripts\train.py`

`train.py` для каждой КС читает исходники, сохраняет
`artifacts/{ks}_calendar.csv`, обучает `P_in` и `P_out` с early stopping по
ноябрю, считает MAPE за ноябрь/декабрь, пишет
`artifacts/{ks}_2023-11.csv`, `{ks}_2023-12.csv`, `{ks}_history.csv`,
`{ks}_forecast.csv`, `{ks}_example.csv`, `metrics.csv`. В конце печатает
`December MAPE % ... pass ...` (порог ≤ 10%).

Если `artifacts/{ks}_calendar.csv` уже есть, можно переобучить без исходников:

`python scripts\train.py --calendar`

## Оценка и эксперименты

`python -c "import pandas as pd; print(pd.read_csv('artifacts/metrics.csv').to_string(index=False))"`

Сравнение с naive-бейзлайном (`P(t) = P(t-24)`) — в `metrics.csv`
(`naive_in`, `naive_out`).

## Запуск приложения

`.\START.bat` — первичная установка + запуск.

`.\Run.bat` — запуск (если `.venv` уже есть).

`python main.py` — проверяет health-check и открывает браузер, если сайт уже
работает; иначе запускает Streamlit.

`python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8523 --browser.gatherUsageStats false`

Откроется `http://127.0.0.1:8523`.

## Воспроизводимость

Версии зафиксированы в `requirements-lock.txt` (numpy 2.4.6, pandas 3.1.2,
scikit-learn 1.9.1, lightgbm 4.7.0, streamlit 1.68.0, openpyxl 3.1.5,
pytest 9.2.0, python-docx 1.2.0). `configs/settings.json` фиксирует
`random_state: 42`, `n_estimators: 90`, `learning_rate: 0.06`,
`num_leaves: 15`, `min_child_samples: 80`, `deterministic: true`,
`force_col_wise: true`. Запускайте из корня проекта.

## Типичные проблемы

| Проблема | Решение |
|---|---|
| `py -3.11` не найден | Python 3.11 не установлен или без Launcher. Поставьте с python.org |
| `Activate.ps1` заблокирован | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `No module named streamlit` | Не тот интерпретатор: активируйте `.venv` |
| `Cannot save file into a non-existent directory: 'artifacts'` | Создайте папку: `New-Item -ItemType Directory artifacts` или запустите `START.bat` |
| `Нет модели КС-XX` | Нет `artifacts/{ks}.json`. Выполните `python scripts\train.py` |
| `Слишком много пропусков давления за последние 169 часов` | Загруженный CSV имеет >30% NaN/нулей в последних 169 ч (например, станционный `КС-XXP_in_out.csv` с шагом 2 ч). Для UI нужны почасовые `artifacts/{ks}_history.csv` / `{ks}_example.csv` |
| `Нужны оба давления за последний час` | В последней строке CSV пустой `P_in` или `P_out` |
| `Проверьте историю измерений` | CSV не по формату: нужны `DateTime`, `P_in`, `P_out` (или русские `Время`, `Входное давление`, `Выходное давление`), хронологический порядок, без часового пояса |
| `Нет отметок на границах 169-часового окна` | Выбранная дата или файл не покрывают 169 ч до начала прогноза |
| Порт 8523 занят | Остановите предыдущий экземпляр (`Ctrl+C`) или `--server.port 8530` |