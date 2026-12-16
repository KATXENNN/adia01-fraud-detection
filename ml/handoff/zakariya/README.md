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
