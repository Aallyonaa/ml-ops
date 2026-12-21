# Прогноз цены жилья на Inside Airbnb

Задача регрессии — оценить цену за ночь по характеристикам объявления. Используем 20 151 объявление из учебного CSV Inside Airbnb. Целевая колонка — `price`. В модели учитываем тип жилья и комнаты, район, вместимость, число спален, ванных и кроватей, минимальное число ночей и координаты. Идентификатор объявления и дату снимка в модель не передаём.

Данные в Yandex Object Storage — `s3://mlops26-course-bucket/prepared/listings.csv`.

## Структура

- `01_read_data.ipynb` — чтение из S3, проверка локальной копии, train/test и сравнение с медианным прогнозом.
- `02_pipeline.ipynb` — обучение и проверка сохранённого sklearn Pipeline.
- `data.py`, `model.py`, `train.py` — загрузка данных, пайплайн и пакетное обучение.
- `api.py`, `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` — сервис предсказаний и запуск контейнеров.

## Настройка S3

Задайте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в переменных окружения до запуска ноутбуков или Compose. Для Docker Compose эти переменные также можно задать в локальном `.env`. Ключи выдавались в Telegram курса.

В PowerShell подставьте выданные значения вместо заглушек:

```powershell
$env:AWS_ACCESS_KEY_ID = 'ID_КЛЮЧА'
$env:AWS_SECRET_ACCESS_KEY = 'СЕКРЕТНЫЙ_КЛЮЧ'
```

Запускайте Jupyter или Docker Compose из того же окна PowerShell. Эти переменные действуют до закрытия окна.

По умолчанию используется `https://storage.yandexcloud.net` и регион `ru-central1`. При необходимости параметры задаются через `S3_BUCKET`, `S3_KEY`, `S3_ENDPOINT_URL` и `AWS_DEFAULT_REGION`.

## Запуск ноутбуков

Используйте Python 3.13. Из корня проекта выполните:

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Запустите ячейки каждого ноутбука сверху вниз. При разбиении 80/20 с `random_state=42` медианный прогноз даёт MAE 144.01 и RMSE 368.31. Ridge даёт MAE 116.33 и RMSE 324.51. Метрики приведены в единицах столбца `price`.

## Запуск Docker Compose

```bash
docker compose up --build
```

Сервис `train` читает данные из S3, обучает Pipeline и сохраняет `model.pkl` в том `model-data`. После успешного завершения обучения запускается `api` и один раз загружает модель из этого тома.

Пример запроса в PowerShell:

```powershell
$listing = @{
    room_type = "Entire home/apt"
    property_type = "Entire rental unit"
    accommodates = 2
    bedrooms = 1
    minimum_nights = 2
    latitude = 51.51
    longitude = -0.12
} | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType application/json -Body $listing
```

В проверочном запуске API вернул `HTTP 200` и оценку цены за ночь:

```json
{"prediction": 137.07}
```

## ДЗ2. Эксперименты с MLflow

Установите зависимости и запустите ноутбук 03_mlflow.ipynb с настроенным доступом к S3.

```bash
python -m pip install -r requirements-mlflow.txt jupyterlab
python -m jupyterlab
```

В ноутбуке сравниваются три значения alpha для Ridge на одинаковом разбиении данных. MLflow сохраняет параметры, MAE, RMSE и model.pkl для каждого запуска. Метаданные сохраняются локально в mlflow.db, артефакты — в локальном хранилище MLflow.

В ходе обучения также создаются два CSV с прогнозами Ridge (alpha=1): data/baseline_predictions.csv по обучающей выборке и data/new_predictions.csv по тестовой выборке. Они нужны для демонстрации анализа предсказаний.

## Тестирование

```bash
python -m pip install -r requirements-test.txt
pytest
```

Проверяются чтение CSV через mock S3, подготовка данных, работа Pipeline, сохранение и загрузка модели, запрос POST /predict через TestClient. Тесты работают на небольшой таблице без доступа к S3.

## CI

GitHub Actions запускает pytest на Python 3.13 при push и pull_request. Результаты доступны во вкладке Actions.

## Анализ предсказаний в Streamlit

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

Откройте приложение в браузере (обычно http://localhost:8501). Загрузите базовый и новый CSV со столбцом prediction, например data/baseline_predictions.csv и data/new_predictions.csv, созданные ноутбуком MLflow. Можно загрузить свои CSV с прогнозами. Приложение показывает число объектов, статистики, распределения и сравнение квантилей. Для запуска S3 и API не нужны.
