import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from data import FEATURES, prepare_data, read_s3_csv
from model import load_model, make_model, save_model


@pytest.fixture
def sample():
    return pd.DataFrame({
        "price": ["$80", "$100", "$120", "$150", "bad"],
        "room_type": ["Private room", "Private room", "Entire home/apt", "Entire home/apt", "Private room"],
        "accommodates": [1, 2, 3, 4, 1],
        "bedrooms": [1, 1, None, 2, 1],
    })


def test_read_and_prepare(monkeypatch, sample):
    class FakeS3:
        def get_object(self, Bucket, Key):
            assert Bucket == "test-bucket"
            assert Key == "test.csv"
            return {"Body": io.BytesIO(sample.to_csv(index=False).encode())}

    monkeypatch.setattr("data.boto3.client", lambda *args, **kwargs: FakeS3())
    X, y = prepare_data(read_s3_csv("test-bucket", "test.csv"))
    assert list(X.columns) == FEATURES
    assert y.tolist() == [80, 100, 120, 150]
    assert len(X) == 4


def test_pipeline(sample):
    X, y = prepare_data(sample)
    pipeline = make_model().fit(X, y)
    transformed = pipeline.named_steps["preprocess"].transform(X)
    assert transformed.shape[0] == len(y)

    new = X.copy()
    new["room_type"] = "New category"
    predictions = pipeline.predict(new)
    assert len(predictions) == len(new)
    assert np.isfinite(predictions).all()


def test_save_and_load(sample, tmp_path):
    X, y = prepare_data(sample)
    pipeline = make_model().fit(X, y)
    path = tmp_path / "model.pkl"
    save_model(pipeline, path)
    np.testing.assert_allclose(load_model(path).predict(X), pipeline.predict(X))


def test_api(sample, tmp_path, monkeypatch):
    X, y = prepare_data(sample)
    pipeline = make_model().fit(X, y)
    path = tmp_path / "model.pkl"
    save_model(pipeline, path)
    monkeypatch.setenv("MODEL_PATH", str(path))

    listing = {"room_type": "Private room", "accommodates": 2}
    expected = round(float(pipeline.predict(
        pd.DataFrame([listing], columns=FEATURES)
    )[0]), 2)
    with TestClient(app) as client:
        response = client.post("/predict", json=listing)
        assert response.status_code == 200
        assert response.json()["prediction"] == pytest.approx(expected)
