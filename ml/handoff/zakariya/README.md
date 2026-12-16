# Modèle A pour le Job 3 — format natif XGBoost JSON

Contenu du dossier :

| Fichier | Rôle |
|---|---|
| `xgb-paysim-A2-20261216-194846.json` | modèle A, format natif XGBoost, **188 arbres** (seulement les arbres retenus) |
| `metadata.json` | ordre des features, seuils, version du modèle, version de xgboost à l'export, empreintes SHA-256 |
| `sample_50.parquet` | 50 transactions de **val** (jamais de test, sans `is_fraud`) : colonnes Silver, 7 features, `expected_score`, `expected_level` |
| `check_model.py` | vérification autonome (xgboost, pandas, numpy, pyarrow) |

## Vérifier dans le conteneur Spark

`ml/` n'est pas monté dans le conteneur : on copie le dossier. Depuis la racine du dépôt, sur la machine hôte :

```bash
docker cp ml/handoff/zakariya spark:/tmp/zakariya
docker exec -w /tmp/zakariya spark python check_model.py
```

Résultat attendu : la version de xgboost, l'écart maximal, `changements de niveau : 0` et `OK` à la fin
(code de sortie 0). Réussite = empreinte identique, écart <= 1e-5 et 0 changement de niveau ; sinon `ECHEC`
(code de sortie 1).

## Utiliser le modèle

- Features : celles de `streaming/features.py` `add_features`, **dans l'ordre de `metadata.json`** :
  `amount, hour_of_day, type_PAYMENT, type_TRANSFER, type_CASH_OUT, type_DEBIT, type_CASH_IN`.
- Score = `Booster.predict(DMatrix(X en float32, feature_names=features))` : probabilité de fraude.
- Niveaux (même règle `>=` que le Job 3) : `CRITICAL` si score >= 0.939, `SUSPECT` si score >= 0.645, sinon `OK`.
  Avec ce modèle : `THRESHOLD_SUSPECT=0.645` et `THRESHOLD_CRITICAL=0.939` (les valeurs par défaut 0.5 / 0.85
  ne conviennent pas à ce modèle).
- `model_version` à écrire dans Gold et dans les alertes : `xgb-paysim-A2-20261216-194846`.

## Plan A : brancher le modèle dans le Job 3 avec `score_udf.py`

`score_udf.py` (même dossier) n'utilise que pyspark, pandas, numpy et xgboost, déjà dans l'image.
Il charge le JSON une fois par worker Python, vérifie l'empreinte SHA-256 et renvoie un score `double`.
Testé sur tout val (954 393 transactions) avec xgboost 2.1.4 et 3.2.0 : écart 0, 0 changement de niveau.

### 1. Rendre le dossier visible dans le conteneur

Sans modifier `docker-compose.yml`, le plus simple est de passer par `./data`, déjà monté sur `/app/data`
(sur la machine hôte, depuis la racine du dépôt ; ne pas committer cette copie, `data/**` passe par Git LFS) :

```bash
mkdir -p data/models && cp -R ml/handoff/zakariya data/models/zakariya
```

### 2. Lignes à changer dans `streaming/job3_silver_to_gold.py`

Imports (ajouter `sys`, retirer ceux qui ne servent plus) :

```python
# avant
import argparse
import os
...
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
...
from model_store import get_latest, model_path

# après
import argparse
import os
import sys
```

Constantes :

```python
# avant
T_SUSPECT = float(os.getenv("THRESHOLD_SUSPECT", "0.5"))
T_CRITICAL = float(os.getenv("THRESHOLD_CRITICAL", "0.85"))

# après
MODEL_DIR = os.getenv("MODEL_DIR", "/app/data/models/zakariya")
T_SUSPECT = float(os.getenv("THRESHOLD_SUSPECT", "0.645"))
T_CRITICAL = float(os.getenv("THRESHOLD_CRITICAL", "0.939"))
```

Chargement (le fallback est gardé tel quel) :

```python
# avant
def load_model():
    try:
        version = get_latest()
        model = PipelineModel.load(model_path(version))
        print(f"Modèle chargé : {version}", flush=True)
        return model, version
    except Exception as e:
        print(f"!! Modèle indisponible ({type(e).__name__}) -> fallback par règles", flush=True)
        return None, "fallback-rules"

# après
def load_model(spark):
    try:
        sys.path.insert(0, MODEL_DIR)
        from score_udf import load_metadata
        meta = load_metadata(MODEL_DIR)          # refuse le modèle si l'empreinte SHA-256 ne correspond pas
        spark.sparkContext.addPyFile(os.path.join(MODEL_DIR, "score_udf.py"))   # import possible dans les workers
        version = meta["model_version"]          # xgb-paysim-A2-20261216-194846
        print(f"Modèle chargé : {version}", flush=True)
        return MODEL_DIR, version
    except Exception as e:
        print(f"!! Modèle indisponible ({type(e).__name__}) -> fallback par règles", flush=True)
        return None, "fallback-rules"
```

Score (seule la branche « modèle » change) :

```python
# avant
    if model is not None:
        scored = model.transform(feat).withColumn("fraud_score", vector_to_array("probability")[1])

# après
    if model is not None:
        from score_udf import add_score
        scored = add_score(feat, model)          # model = MODEL_DIR ; colonne fraud_score (double)
```

Dans `main()` :

```python
# avant
    model, version = load_model()
# après
    model, version = load_model(spark)
```

Le reste (niveaux `alert_level`, MERGE Gold, alertes Kafka, fallback par règles) ne change pas.

**Attention au fallback** : ses scores fixes (0,9 / 0,6 / 0,05) passent par les mêmes seuils. Avec 0,645 / 0,939,
0,9 devient SUSPECT (au lieu de CRITICAL) et 0,6 devient OK (au lieu de SUSPECT). Si l'on veut garder le
comportement actuel du fallback, il faut lui appliquer ses propres seuils 0,5 / 0,85 (à décider par Zakariya).
Le contrat Gold (`docs/gold_contract.md`) indique encore les seuils 0,5 / 0,85 : à mettre à jour (0,645 / 0,939).

### 3. Ce qu'on a observé sur un Gold simulé (val)

Le fallback par règles actuel, appliqué aux 6 premières heures de val, lève 20 116 alertes CRITICAL
pour une précision de 0,0022 (`ml/reports/model_metrics_simulation.json`) : il ne doit servir qu'en secours.
