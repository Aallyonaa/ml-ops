# Прогноз цены жилья на Inside Airbnb

Задача регрессии — оценить цену за ночь по характеристикам объявления. Учебные данные лежат в Yandex Object Storage: `s3://mlops26-course-bucket/prepared/listings.csv`.

## Окружение

Создайте виртуальное окружение Python и установите зависимости из `requirements.txt`. Для чтения из S3 задайте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в переменных окружения до запуска Python. Endpoint — `https://storage.yandexcloud.net`, регион — `ru-central1`. Для другого источника задайте `S3_BUCKET`, `S3_KEY`, `S3_ENDPOINT_URL` и `AWS_DEFAULT_REGION`.

Результаты обучения и локальные копии данных хранятся вне Git.
