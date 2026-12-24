"""Promote the latest ready version to the MLflow production alias."""

import os


def main() -> None:
    if not os.getenv("MLFLOW_TRACKING_URI"):
        raise SystemExit("Définissez MLFLOW_TRACKING_URI pour utiliser le Lab 7.")
    if __package__:
        from .mlflow_registry import activate, versions
    else:
        from mlflow_registry import activate, versions
    activate(versions()[-1])


if __name__ == "__main__":
    main()
