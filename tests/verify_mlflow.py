"""Check the active API against the Joblib artifact of a trusted local MLflow run."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import requests
from mlflow.tracking import MlflowClient


def main(version: int, api: str) -> None:
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    mv = client.get_model_version_by_alias("churn_model", "production")
    assert mv.status == "READY" and int(mv.version) == version
    run = client.get_run(mv.run_id)
    assert run.info.status == "FINISHED"
    assert client.get_experiment(run.info.experiment_id).name == "mlops-lab-01"
    assert {"seed", "version", "gate_f1", "threshold"} <= run.data.params.keys()
    assert {"accuracy", "precision", "recall", "f1", "baseline_f1"} <= run.data.metrics.keys()
    files = {a.path for a in client.list_artifacts(mv.run_id, "model")}
    assert {"model/MLmodel", "model/model.pkl"} <= files
    artifact = "exported_models/" + run.data.tags["model_file"]
    with TemporaryDirectory() as tmp:
        path = Path(client.download_artifacts(mv.run_id, artifact, tmp))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == run.data.tags["model_sha256"]
        model = joblib.load(path)

    name = f"churn_model@production (v{version})"
    for route, status in [("health", "ok"), ("ready", "ready"), ("startup", "ok")]:
        response = requests.get(f"{api}/{route}", timeout=90)
        response.raise_for_status()
        body = response.json()
        assert body["status"] == status and body["current_model"] == name
        print(route, response.status_code, name)

    for tenure, complaints, minutes in [(48, 0, 60), (2, 5, 10), (26, 1, 30)]:
        features = dict(tenure_months=tenure, num_complaints=complaints,
                        avg_session_minutes=minutes, plan_type="premium", region="EU")
        expected = float(model.predict_proba(pd.DataFrame([features]))[0, 1])
        response = requests.post(f"{api}/predict", json=features, timeout=30)
        response.raise_for_status()
        result = response.json()
        assert result["model_version"] == name
        assert result["probability"] == round(expected, 6)
        assert result["prediction"] == int(expected >= float(run.data.params["threshold"]))
        print("predict", response.status_code, result["prediction"], result["probability"])
    print("Verified", mv.run_id, run.data.params, run.data.metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    main(args.version, args.api)
