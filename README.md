# MLOps Lab 03 — Reproducible training and CI

**MLOps Pipeline Labs · 3 of 3** · [Lab 01 — Local model lifecycle](https://github.com/salmaessaid/MlOps-lab-01) · [Lab 02 — Promotion and versioning](https://github.com/salmaessaid/MlOps-lab-02) · [Guide en français](#guide-en-français)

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

## Run on Windows

Run from the repository root with Python 3.11 and PowerShell.

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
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

## Guide en fran?ais

Projet local de prédiction du churn sur des données synthétiques. Le pipeline entraîne une régression logistique, ajuste son seuil sur la validation et effectue l'évaluation sur un jeu de test distinct.

### Installer l’environnement

Depuis le dossier `MlOps-lab-03`, avec Python 3.11

```powershell
py -3.11 -m venv venv_mlops
.\venv_mlops\Scripts\python.exe -m pip install -r requirements.txt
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

#### Exécuter avec Python 3.11 sous PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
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
