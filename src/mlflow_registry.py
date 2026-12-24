"""MLflow operations shared by the training CLI, alias commands and API."""

import os
from functools import lru_cache

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

MODEL_NAME = "churn_model"
ALIAS = "production"
TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)


def versions() -> list[int]:
    numbers = set()
    token = None
    while True:
        page = client.search_model_versions(
            f"name='{MODEL_NAME}'", page_token=token,
        )
        numbers.update(int(v.version) for v in page if v.status == "READY")
        token = page.token
        if not token:
            break
    if not numbers:
        raise ValueError("Aucune version disponible. Lancez train.py.")
    return sorted(numbers)


def active_version() -> int:
    return int(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)


def activate(version: int) -> None:
    client.set_registered_model_alias(MODEL_NAME, ALIAS, str(version))
    print(f"{MODEL_NAME}@{ALIAS} -> v{version}")


def rollback(target: str | None = None) -> None:
    available = versions()
    if target is not None:
        version = int(target)
        if version not in available:
            raise ValueError(f"Version inconnue. Versions disponibles : {available}")
    else:
        try:
            current = active_version()
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            current = available[-1]
        previous = [v for v in available if v < current]
        if not previous:
            raise ValueError("Aucune version antérieure disponible.")
        version = previous[-1]
    activate(version)


@lru_cache(maxsize=2)
def load_version(version: int):
    """Pin both the model and its decision threshold to the same run."""
    mv = client.get_model_version(MODEL_NAME, str(version))
    threshold = float(client.get_run(mv.run_id).data.params["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Seuil MLflow invalide.")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    return model, threshold
