from __future__ import annotations


"""
API FastAPI de prédiction de churn pour le lab MLOps.


Ce service :
- résout la version de production dans MLflow ou utilise le registre local ;
- expose un endpoint `/health` pour vérifier l'état de l'API et du modèle ;
- expose un endpoint `/predict` pour faire une prédiction de churn à partir
  de features simples (tenure, plaintes, durée de session, type d’abonnement,
  région) ;
- journalise chaque requête de prédiction dans `logs/predictions.log` au
  format JSON (une ligne par prédiction).


Cette API illustre une étape "Serve" dans un pipeline MLOps minimal :
un modèle versionné est promu côté registry, puis utilisé par un service
d’inférence léger.
"""


import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional


import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Constantes de chemin
# ---------------------------------------------------------------------------


ROOT: Path = Path(__file__).resolve().parents[1]
MODELS_DIR: Path = ROOT / "models"
REGISTRY_DIR: Path = ROOT / "registry"
CURRENT_MODEL_PATH: Path = REGISTRY_DIR / "current_model.txt"
USE_MLFLOW = bool(os.getenv("MLFLOW_TRACKING_URI"))
LOG_PATH = ROOT / "logs" / ("mlflow_predictions.log" if USE_MLFLOW else "predictions.log")


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------


app = FastAPI(title="MLOps Lab 01 - Churn API")


# ---------------------------------------------------------------------------
# Schéma d'entrée (Pydantic)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """
    Modèle de requête pour l'endpoint /predict.


    Champs
    ------
    tenure_months : int
        Ancienneté du client en mois (>= 0).
    num_complaints : int
        Nombre de plaintes enregistrées (>= 0).
    avg_session_minutes : float
        Durée moyenne de session en minutes (>= 0).
    plan_type : str
        Type d’abonnement ("basic", "premium", etc.). Normalisé en minuscules.
    region : str
        Région ("NA", "EU", "AF", "AS", ...). Normalisée en majuscules.
    request_id : Optional[str]
        Identifiant de corrélation optionnel fourni par le client.
    """


    tenure_months: int = Field(..., ge=0, le=200)
    num_complaints: int = Field(..., ge=0, le=50)
    avg_session_minutes: float = Field(..., ge=0.0, le=500.0)
    plan_type: str
    region: str
    request_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Chargement du modele et journalisation
# ---------------------------------------------------------------------------


def local_model_name() -> str:
    """
    Lit le nom du modèle courant dans le fichier de registry.


    Retour
    ------
    str
        Nom du fichier modèle (ex. "churn_model_v1_20251210_120000.joblib").


    Exceptions
    ----------
    FileNotFoundError
        Si le fichier n'existe pas ou est vide.
    """
    if not CURRENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Aucun modèle courant. Activez un modele accepte avec register.py."
        )


    name = CURRENT_MODEL_PATH.read_text(encoding="utf-8").strip()
    if not name:
        raise FileNotFoundError(
            "Fichier current_model.txt vide. Aucun modèle activé."
        )


    return name


@lru_cache(maxsize=2)
def load_model(name: str) -> Any:
    """Load a versioned model from the local registry."""
    if Path(name).name != name:
        raise ValueError("Nom de fichier invalide dans le registre.")
    return joblib.load(MODELS_DIR / name)


def log_prediction(payload: dict[str, Any]) -> None:
    """
    Ajoute une ligne de log JSON dans le fichier de prédictions.


    Chaque prédiction est stockée sur une seule ligne, au format JSON,
    ce qui permet une ingestion facile par un outil de log / monitoring.


    Paramètres
    ----------
    payload : dict[str, Any]
        Dictionnaire représentant la prédiction et son contexte.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Endpoints FastAPI
# ---------------------------------------------------------------------------


def load_model_if_needed() -> tuple[str, Any, float]:
    """Resolve the alias every time, then load by immutable version."""
    if USE_MLFLOW:
        from .mlflow_registry import ALIAS, MODEL_NAME, active_version, load_version

        version = active_version()
        model, threshold = load_version(version)
        return f"{MODEL_NAME}@{ALIAS} (v{version})", model, threshold

    name = local_model_name()
    if not (MODELS_DIR / name).is_file():
        raise FileNotFoundError(name)
    return name, load_model(name), get_threshold(name)


def checked_model() -> tuple[str, Any, float]:
    try:
        return load_model_if_needed()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Modèle actif indisponible.") from exc


@app.get("/health")
def health() -> dict[str, Any]:
    name, _, _ = checked_model()
    return {"status": "ok", "current_model": name}


def get_threshold(model_name: str) -> float:
    history_path = REGISTRY_DIR / "metadata.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    entry = next(
        item for item in history
        if item["model_file"] == model_name and item["passed_gate"]
    )
    return float(entry["threshold"])


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    """
    Endpoint de prédiction de churn.


    Reçoit les features d’un client, applique le modèle courant et retourne :
    - la prédiction binaire (0 = reste, 1 = churn),
    - la probabilité de churn,
    - la latence d'inférence en millisecondes,
    - le nom du modèle utilisé,
    - l'identifiant de requête (s'il est fourni).


    Paramètres
    ----------
    req : PredictRequest
        Données d'entrée validées par Pydantic.


    Retour
    ------
    dict
        Résultat de la prédiction et métadonnées associées.


    Exceptions
    ----------
    HTTPException
        - 503 si le modèle ne peut pas être chargé,
        - 400 si une erreur survient lors de la prédiction.
    """
    model_name, model, threshold = checked_model()

    # Normalisation minimale côté API (cohérente avec le prétraitement)
    features = {
        "tenure_months": req.tenure_months,
        "num_complaints": req.num_complaints,
        "avg_session_minutes": req.avg_session_minutes,
        "plan_type": req.plan_type.strip().lower(),
        "region": req.region.strip().upper(),
    }


    X_df = pd.DataFrame([features])


    start = time.perf_counter()
    try:
        proba = float(model.predict_proba(X_df)[0][1])
        pred = int(proba >= threshold)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Erreur de prédiction : {exc}",
        ) from exc
    latency_ms = (time.perf_counter() - start) * 1000.0


    out: dict[str, Any] = {
        "request_id": req.request_id,
        "model_version": model_name,
        "prediction": pred,
        "probability": round(proba, 6),
        "latency_ms": round(latency_ms, 3),
        "features": features,
        "ts": int(time.time()),
    }


    log_prediction(out)
    return out


@app.get("/startup")
def startup() -> dict[str, Any]:
    if USE_MLFLOW:
        return health()
    try:
        name = local_model_name()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "current_model": name}


@app.get("/ready")
def ready() -> dict[str, Any]:
    name, _, _ = checked_model()
    return {"status": "ready", "current_model": name}
