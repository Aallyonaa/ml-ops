import os
from contextlib import closing

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")
S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
FEATURES = [
    "room_type", "property_type", "neighbourhood_cleansed", "accommodates",
    "bedrooms", "bathrooms", "beds", "minimum_nights", "latitude", "longitude",
]
CATEGORICAL = ["room_type", "property_type", "neighbourhood_cleansed"]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]


def read_s3_csv(bucket, key):
    client = boto3.client(
        "s3", endpoint_url=S3_ENDPOINT,
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as stream:
        return pd.read_csv(stream, low_memory=False)


def read_data(bucket=S3_BUCKET, key=S3_KEY, local_path=None):
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError):
        if local_path is None:
            raise
        print(f"S3 недоступен. Читаю {local_path}.")
        return pd.read_csv(local_path, low_memory=False)


def prepare_data(frame):
    if "price" not in frame:
        raise ValueError("В исходном CSV отсутствует колонка price")
    target = pd.to_numeric(
        frame["price"].astype("string").str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    ).astype("float64")
    valid = target.notna() & (target > 0) & (target < float("inf"))
    features = frame.loc[valid].reindex(columns=FEATURES).copy()
    for column in NUMERIC:
        features[column] = pd.to_numeric(features[column], errors="coerce").astype("float64")
    for column in CATEGORICAL:
        features[column] = features[column].fillna("unknown").astype(str)
    if not any(column in frame for column in FEATURES):
        raise ValueError("В исходном CSV отсутствуют признаки модели")
    return features, target.loc[valid]
