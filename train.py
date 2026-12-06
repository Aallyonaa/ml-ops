import os

from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from data import prepare_data, read_data
from model import make_model, save_model


def main():
    X, y = prepare_data(read_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )
    pipeline = make_model().fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
    path = os.getenv("MODEL_PATH", "artifacts/model.pkl")
    save_model(pipeline, path)
    print(f"Pipeline saved to {path}")


if __name__ == "__main__":
    main()
