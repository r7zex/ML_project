# ML_project

Командный ML-проект: прогноз дополнительных уникальных кликов рекламных email-рассылок.

**Таргет:** `campaign_unique_clicks_count_1440 - campaign_unique_clicks_count_30`.

**Датасет:** [SendGuard900K на Zenodo](https://zenodo.org/records/17985618). Полный CSV скачивается командой `python download_data.py` и сохраняется в `data/raw/`.

## Ноутбуки

| Файл | Ответственный | Что загружать |
|---|---|---|
| `00_baseline.ipynb` | Михаил | Общие baseline-эксперименты |
| `01_elizaveta_target_analysis.ipynb` | Елизавета | Анализ таргета |
| `02_alexandra_data_cleaning.ipynb` | Александра | Очистка данных |
| `03_mikhail_anomaly_detection.ipynb` | Михаил | Поиск и обработка аномалий |
| `04_alexey_feature_analysis.ipynb` | Алексей | Анализ и генерация признаков |

Итоговый общий EDA пока не создаём. Он будет собран после получения ноутбуков участников.

## Метрики

Основная: WAPE. Дополнительные: MdAPE, SLA Hit Rate и MAE. Реализация находится в `src/metrics.py`.

## Запуск

```bash
pip install -r requirements.txt
python download_data.py
jupyter lab
```

Общие функции находятся в `src/`. Перед экспериментами используем общий временной split из `src/split.py`.

## Важно

Исходный CSV не хранится в GitHub. Файл около 322 MB, а GitHub блокирует обычные Git-файлы размером больше 100 MiB. Кроме того, на странице Zenodo указано `Copyright (C) 2025 Freshmail`, поэтому датасет не перепубликуем в публичном репозитории. Скачиваем его из первоисточника.
