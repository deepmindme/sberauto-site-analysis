# Анализ сайта «СберАвтоподписка»

В этом проекте я решаю учебную задачу бинарной классификации: по данным одного визита на сайт нужно предсказать вероятность целевого действия пользователя.

## Данные

- `ga_sessions.csv` — данные визитов, одна строка соответствует одной сессии.
- `ga_hits.csv` — события внутри сессий.
- Таргет строится из `ga_hits`: `target = 1`, если в сессии было хотя бы одно целевое действие.

Целевые действия:

```python
[
    "sub_car_claim_click",
    "sub_car_claim_submit_click",
    "sub_open_dialog_click",
    "sub_custom_question_submit_click",
    "sub_call_number_click",
    "sub_callback_submit_click",
    "sub_submit_success",
    "sub_car_request_submit_click",
]
```

`ga_hits` я использую только для построения таргета. Признаки модели беру из `ga_sessions`, чтобы не допустить утечки целевого события в признаки.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Обучение модели

Полное обучение:

```bash
python3 -m src.train
```

Если нужно быстро проверить код, можно запустить обучение на выборке:

```bash
python3 -m src.train --sample-size 200000
```

После обучения появятся файлы:

- `models/model.joblib` — sklearn pipeline;
- `models/metadata.json` — метрики, threshold, список признаков;
- `models/interpretation.json` — коэффициенты и permutation importance.

## Запуск API

```bash
uvicorn src.api:app --reload
```

Проверка:

```bash
curl http://127.0.0.1:8000/health
```

Пример предсказания:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "visit_date": "2021-12-23",
    "visit_time": "14:36:32",
    "visit_number": 1,
    "utm_source": "ZpYIoDJMcFzVoPFsHGJL",
    "utm_medium": "banner",
    "utm_campaign": "LEoPHuyFvzoNfnzGgfcd",
    "utm_adcontent": "vCIpmpaGBnIQhyYNkXqp",
    "utm_keyword": "puhZPIYqKXeFPaUviSjo",
    "device_category": "mobile",
    "device_os": "Android",
    "device_brand": "Huawei",
    "device_model": null,
    "device_screen_resolution": "360x720",
    "device_browser": "Chrome",
    "geo_country": "Russia",
    "geo_city": "Moscow"
  }'
```

Ответ:

```json
{
  "target_probability": 0.123,
  "target_class": 1,
  "threshold": 0.08
}
```

## Проверки

```bash
python3 -m unittest discover
```

Проверки нужны для самопроверки проекта: feature engineering, наличие обученных артефактов, качество модели выше ориентира ROC-AUC 0.65 и базовые сценарии FastAPI.

## Структура

- `notebooks/01_site_analysis.ipynb` — аналитический отчет.
- `src/data.py` — загрузка данных, построение таргета, feature engineering.
- `src/train.py` — обучение и сохранение модели.
- `src/api.py` — FastAPI-сервис.
- `models/` — артефакты обученной модели.
