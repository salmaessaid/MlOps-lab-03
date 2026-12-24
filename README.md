# MLOps Churn — Labs 3 à 7

**[Lab 5 — Docker](#lab-5--docker-et-docker-compose) · [Lab 6 — Kubernetes](#lab-6--kubernetes-avec-minikube) · [Lab 7 — MLflow](#lab-7--mlflow-et-registre-de-modèles)** · [Lab 01 — Local model lifecycle](https://github.com/salmaessaid/MlOps-lab-01) · [Lab 02 — Promotion and versioning](https://github.com/salmaessaid/MlOps-lab-02) · [Guide en français](#guide-en-français)

This lab packages a synthetic churn prediction pipeline with DVC and GitHub Actions. A scikit-learn classifier is evaluated against a separate test set. Model promotion is controlled by a minimum F1 score and comparison with a baseline. The project includes local serving through FastAPI, monitoring based on prediction logs and a rollback workflow for accepted model versions.

```mermaid
flowchart LR
    A[Generate synthetic data] --> B[Prepare data]
    B --> C[Train candidate]
    C --> D[Evaluate on held-out data]
    D --> E{Promotion gate}
    E -->|Accepted| F[Active model]
    E -->|Rejected| G[Keep current model]
    F --> H[FastAPI service]
    H --> I[Prediction logs and drift checks]
```

## Lab 5 — Docker et Docker Compose

La cible `lab5` du [Dockerfile](Dockerfile) sert le modèle actif avec scikit-learn 1.9.1. Sur un clone neuf, suivre [l’installation et le pipeline PowerShell](#installer-lenvironnement) avec [requirements-lab5.txt](requirements-lab5.txt) pour générer les données, le modèle et le registre. Ces fichiers restent locaux.

```powershell
docker compose up -d --build
Invoke-RestMethod http://localhost:8000/health
docker compose logs churn-api
docker compose down
```

Le [service Compose](docker-compose.yml) expose FastAPI sur le port 8000 et conserve les prédictions dans `logs/`. Tester `POST /predict` avant l’arrêt via [Swagger](http://localhost:8000/docs).

## Lab 6 — Kubernetes avec Minikube

Les [manifestes Kubernetes](k8s/) déploient deux réplicas, un Service NodePort, une ConfigMap et une NetworkPolicy. Le Job entraîne et valide le modèle sur un PVC de 5 Gi partagé avec l’API. Les sondes vérifient `/startup`, `/ready` et `/health`.

La cible Docker par défaut utilise Python 3.12 et [scikit-learn 1.7.2](requirements.txt). Elle nécessite `data/processed.csv` généré par le pipeline ci-dessous. Depuis la racine du dépôt, avec un profil Minikube actif prenant en charge les NetworkPolicies, exécuter ces commandes sur un namespace neuf.

```powershell
docker build -t churn-api:v1 .
minikube image load churn-api:v1
kubectl create namespace churn-mlops
kubectl config set-context --current --namespace=churn-mlops
(Get-Content -Raw k8s/secret.yaml.example).Replace('__TOKEN__', [guid]::NewGuid().ToString('N')) | kubectl apply -f -
kubectl apply -f k8s/pvc.yaml -f k8s/configmap.yaml -f k8s/job-train.yaml
kubectl wait --for=condition=complete job/churn-train --timeout=180s
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/networkpolicy.yaml
kubectl rollout status deployment/churn-api
kubectl port-forward svc/churn-api-service 30080:80
```

Le [modèle de Secret](k8s/secret.yaml.example) ne contient aucune valeur réelle. Après quelques prédictions via [Swagger](http://127.0.0.1:30080/docs), lancer `kubectl exec deployment/churn-api -- python src/monitor_drift.py` dans un second terminal.


## Lab 7 — MLflow et registre de modèles

L’expérience `mlops-lab-01` conserve les paramètres, les métriques de test, les empreintes des fichiers et les exports Joblib. L’entraînement crée une version de `churn_model`. La promotion déplace l’alias `production`. Pour chaque requête, FastAPI résout l’alias et réutilise le modèle et le seuil associés à cette version.

### Démarrage sous PowerShell

Depuis la racine du dépôt, utiliser Python 3.12 et les données synthétiques préparées par le pipeline. Si `data/processed.csv` est absent sur un clone neuf, exécuter `python src/generate_data.py` puis `python src/prepare_data.py` après installation des dépendances.

```powershell
py -3.12 -m venv .venv-lab7
.\.venv-lab7\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lab7.txt
python -m pip check
New-Item -ItemType Directory -Force mlflow/artifacts
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python -m mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --default-artifact-root mlflow-artifacts:/ --artifacts-destination ./mlflow/artifacts --host 127.0.0.1 --port 5000
```

Le serveur [MLflow](http://127.0.0.1:5000) distribue les artefacts par HTTP. SQLAlchemy est limité à la branche 2.0 pour la compatibilité avec MLflow 2.20.1. SQLite, les artefacts et les logs restent locaux.

### Promotion et retour arrière

Dans une deuxième fenêtre, sur un registre neuf, créer les versions 1 et 2 puis servir la dernière version.

```powershell
.\.venv-lab7\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python src/train.py --version v1 --seed 42
python src/train.py --version v2 --seed 43
python src/promote.py
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Dans une troisième fenêtre, vérifier [l’API](http://127.0.0.1:8000/docs) sans la redémarrer. Adapter les numéros si le registre contient déjà des versions. Le test charge le Joblib de confiance du serveur local et compare ses résultats à trois prédictions HTTP.

```powershell
.\.venv-lab7\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python tests/verify_mlflow.py 2
python src/rollback.py
python tests/verify_mlflow.py 1
python src/rollback.py 2
python tests/verify_mlflow.py 2
```

Sans `MLFLOW_TRACKING_URI`, l’API et les scripts des anciens labs utilisent le registre local. DVC force ce mode avec `--local`. Docker Compose et Minikube ne dépendent pas du serveur Windows. Pour revenir au Lab 5, libérer le port 8000 et utiliser une session sans cette variable.


## Run on Windows

Run from the repository root with Python 3.12 and PowerShell.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-lab5.txt
.\.venv\Scripts\Activate.ps1
python -m compileall -q src
dvc dag
dvc repro
dvc metrics show
& $python src/register.py --gate-f1 0.70
```

[`dvc.yaml`](dvc.yaml) defines the generate, prepare, train and evaluate stages. The [GitHub Actions workflow](.github/workflows/mlops-ci-cd.yml) runs a syntax check, validates F1 and simulates delivery to `staging` after a qualifying push to `main`. Review the gate result in the registry before serving an active model.

```powershell
& $python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [the API documentation](http://localhost:8000/docs) for the prediction schema. Use `src/monitor_drift.py` to inspect predictions and `src/rollback.py --help` for the rollback options.

The French guide below includes the original reproducibility results, GitFlow workflow, CI event matrix and rollback procedure.

## Guide en français

Projet local de prédiction du churn sur des données synthétiques. Le pipeline entraîne une régression logistique, ajuste son seuil sur la validation et effectue l'évaluation sur un jeu de test distinct.

### Installer l’environnement

Depuis le dossier `MlOps-lab-03`, avec Python 3.12

```powershell
py -3.12 -m venv venv_mlops
.\venv_mlops\Scripts\python.exe -m pip install -r requirements-lab5.txt
```

### Rejouer le pipeline dans PowerShell

```powershell
$py = '.\venv_mlops\Scripts\python.exe'
& $py src/generate_data.py
& $py src/prepare_data.py
& $py src/train.py --version v1
& $py src/evaluate.py
& $py src/register.py --gate-f1 0.70
```

Le gate exige une F1 d'au moins 0,70 et une F1 strictement supérieure à celle de la baseline. Les métriques sont dans `reports/metrics.json`. Les décisions et les versions figurent dans `registry/metadata.json`.

### Tester l'API et la dérive

Dans une première fenêtre PowerShell, à la racine du projet

```powershell
.\venv_mlops\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Dans une deuxième fenêtre PowerShell, au même emplacement

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '{"tenure_months":30,"num_complaints":30,"avg_session_minutes":35,"plan_type":"basic","region":"EU","request_id":"drift-test"}'
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
.\venv_mlops\Scripts\python.exe src/monitor_drift.py
```

L'API applique le seuil du modèle actif et écrit une ligne JSON par prédiction dans `logs/predictions.log`. Le script de suivi compare les moyennes des dernières requêtes à celles du jeu d'entraînement du modèle actif.

### Versionner et revenir en arrière

```powershell
$py = '.\venv_mlops\Scripts\python.exe'
& $py src/train.py --version v2
& $py src/evaluate.py
& $py src/register.py --gate-f1 0.70
& $py src/rollback.py
```

Le retour automatique nécessite une version acceptée antérieure. Pour choisir une version acceptée précise, utilisez `src/rollback.py --target` avec le nom exact du fichier indiqué dans le registre.



### Lab 4 — GitFlow et CI/CD

Le workflow GitHub Actions valide les scripts de prédiction du churn, reproduit le pipeline DVC depuis des données synthétiques générées par le dépôt et livre les artefacts validés à l’environnement de démonstration `staging`.

#### Exécuter avec Python 3.12 sous PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lab5.txt
python -m compileall -q src
dvc dag
dvc repro
(Get-Content -Raw reports/metrics.json | ConvertFrom-Json).f1
```

DVC enchaîne la génération, la préparation, l’entraînement et l’évaluation. NumPy et pandas traitent les données. Scikit-learn entraîne une régression logistique et ajuste son seuil de décision sur la validation. Le score F1 utilisé par GitHub Actions est mesuré sur le jeu de test distinct. Joblib sérialise le modèle candidat. FastAPI et Uvicorn servent à la démonstration locale de l’API.

#### GitFlow

- Le dépôt local contient les fichiers de travail, les branches et l’historique sur la machine. Le dépôt distant sur GitHub permet de partager les commits, ouvrir des pull requests et déclencher les workflows.
- `develop` intègre les fonctionnalités validées avant leur promotion vers la branche stable `main`.
- `git push -u origin develop` publie la branche et configure `origin/develop` comme branche de suivi pour les prochains push et pull.
- Le workflow est introduit sur `develop` pour valider les changements en intégration avant de les promouvoir sur `main`.
- Une branche `release/*` passe la validation ML avant l’intégration dans `main`. Une branche `feature/*` reçoit le contrôle de syntaxe rapide pour accélérer les itérations.
- Les corrections apportées sur une release sont réintégrées dans `develop` pour qu’elles figurent aussi dans les versions suivantes.

#### Configuration GitHub

- `PY_VERSION` sélectionne Python 3.11. `F1_GATE_THRESHOLD` fixe le score minimal à 0,70. `APP_ENV` indique `staging`. Le seuil est une variable ordinaire car il s’agit d’un critère de validation destiné à être visible.
- Un token ou une clé SSH donne accès à un service et doit être stocké comme secret. `DEMO_SECRET` illustre ce réglage dans GitHub Actions. Le workflow de simulation ne consomme pas sa valeur.
- Une branche Git désigne une version du code. Un environnement GitHub désigne une cible de livraison avec sa configuration, ses secrets et ses règles d’accès.
- Une approbation manuelle de production se configure dans un environnement GitHub `production` avec des réviseurs requis, puis le job de livraison référence cet environnement.

#### Architecture GitHub Actions

| Événement | CI | Validation ML | Livraison staging |
| --- | --- | --- | --- |
| Push sur `feature/*` ou `hotfix/*` | Oui | Ignorée | Ignorée |
| Push sur `develop` ou `release/*` | Oui | Après CI | Ignorée |
| Push sur `main` | Oui | Après CI | Après validation ML et règles de l’environnement |
| Pull request vers `develop` ou `main` | Oui | Ignorée | Ignorée |
| Lancement manuel | Oui | Après CI | Ignorée |

- `ci` vérifie la syntaxe Python. `needs: ci` exige sa réussite avant de lancer `ml_validation`.
- `ml_validation` exécute `dvc dag` et `dvc repro`, lit `reports/metrics.json` et compare le F1 au seuil. Un score inférieur à 0,70 fait échouer le contrôle et bloque la publication des artefacts et la livraison.
- `cd` télécharge les modèles, les métadonnées et les rapports publiés par le job ML, puis simule leur remise à `staging`. Sa condition exige un push sur `main`, ce qui réserve la livraison aux versions intégrées sur la branche stable.
- Le cache pip réutilise les téléchargements des dépendances entre exécutions. Les artefacts ML contiennent les résultats d’une exécution et servent de livrables au job CD.
- Le push résultant d’une fusion vers `main` déclenche la livraison. Le tag identifie le commit livré.

Les résultats des exécutions hébergées figurent dans [GitHub Actions](https://github.com/salmaessaid/MlOps-lab-03/actions).

#### Résultat du test local

Sous Python 3.11.8, la compilation Python, dvc dag et dvc repro ont réussi dans une copie de travail initialement sans données. Le pipeline a généré 1 200 observations et évalué le modèle sur 300 observations de test. F1 obtenu **0,7081**, seuil **0,70**, baseline **0,6957**.

Le premier [push sur develop](https://github.com/salmaessaid/MlOps-lab-03/actions/runs/48841785730) a validé la syntaxe et l’entraînement sur Ubuntu. Le contrôle F1 et la publication des artefacts ont réussi. La livraison staging a été ignorée pour cet événement.
