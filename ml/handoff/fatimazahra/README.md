# Pour le dashboard : qualité du modèle, explications SHAP et fichiers disponibles

## 1. Table `model_metrics` (évaluation différée)

Calculée par `python -m ml.src.model_metrics` à partir de Gold (`scored_transactions`) et de la vérité terrain.
Emplacement : `data/delta/gold/model_metrics` en local, `s3a://gold/model_metrics` plus tard (variable
`MODEL_METRICS_PATH`). Delta Lake, une ligne par fenêtre, `model_version`, `origine` et `niveau`.
Elle ne contient **aucun label par transaction** : uniquement des comptes.

| Colonne | Type | Sens |
|---|---|---|
| fenetre_debut, fenetre_fin | timestamp | fenêtre de temps **simulé** (sur `event_ts`, UTC) |
| duree_fenetre_h | int | 1 ou 24 : les deux durées sont dans la même table, toujours filtrer dessus |
| model_version | string | ex. `xgb-paysim-A2-20261216-194846`, ou `fallback-rules` |
| est_fallback | boolean | vrai pour le fallback par règles du Job 3 : à afficher à part du modèle |
| origine | string | `flux` (transactions rejouées), `injectee` (fraudes injectées par le producer), `inconnue` (sans vérité terrain) |
| niveau | string | `SUSPECT` = alerte SUSPECT **ou** CRITICAL ; `CRITICAL` = alerte CRITICAL. Les deux lignes existent toujours |
| transactions | bigint | transactions de la fenêtre (même valeur sur les deux lignes) |
| transactions_etiquetees | bigint | dont le label est déjà connu |
| en_attente_label | bigint | label pas encore arrivé (délai simulé de 24 h après `event_ts`) |
| sans_verite_terrain | bigint | jamais de label (origine `inconnue`) |
| fraudes_etiquetees | bigint | fraudes parmi les transactions étiquetées |
| alertes | bigint | alertes à ce niveau (étiquetées ou non) |
| alertes_etiquetees | bigint | alertes dont le label est connu |
| vrais_positifs, faux_positifs, faux_negatifs | bigint | sur les transactions étiquetées seulement |
| precision | double | VP / (VP + FP) ; **vide (null) s'il n'y a aucune alerte étiquetée** : afficher « pas de donnée », pas 0 |
| rappel | double | VP / (VP + FN) ; vide s'il n'y a aucune fraude étiquetée |
| date_reference | timestamp | « maintenant » en temps simulé (plus grand `event_ts` de Gold) |
| delai_label_h | double | délai d'arrivée des labels utilisé (24) |
| calcule_le | timestamp | heure réelle du calcul |

Recommandations :
- **Tendance de précision et de rappel : fenêtres de 24 h** (`duree_fenetre_h = 24`). Sur 1 h, il y a trop peu
  de fraudes par fenêtre et les valeurs sautent.
- **Volumes (transactions, alertes) : fenêtres de 1 h** (`duree_fenetre_h = 1`).
- Les fenêtres récentes ont beaucoup de `en_attente_label` : leur précision est provisoire ou vide.
- Ne pas additionner `SUSPECT` et `CRITICAL` (les alertes CRITICAL sont déjà comptées dans `SUSPECT`).

## 2. Seuils du modèle A

`CRITICAL` si score >= **0,939**, `SUSPECT` si score >= **0,645**, sinon `OK` (règle `>=` du Job 3).
Le contrat Gold indique encore 0,5 / 0,85 : ce sont les anciens seuils, à mettre à jour par Zakariya.

## 3. Ce qu'il faut surveiller

Précision au niveau CRITICAL : **0,92 sur val, 0,83 sur test** (exactement 0,9155 puis 0,8268). Le taux de
faux positifs a été multiplié par environ 17 entre val et test : le flux réel peut encore s'écarter.
Afficher la précision CRITICAL sur 24 h avec ces deux repères (0,92 et 0,83).

## 4. Format d'une explication SHAP (une transaction)

Produit par `explain_transaction` (`ml/src/explain.py`). `shap_value` est en log-odds : positif = pousse le score
vers la fraude. Au plus 5 features (le modèle A n'en a que 3 : `amount`, `hour_of_day`, `type`).

```json
{
 "transaction_id": "TX05225755",
 "score": 0.8636226654052734,
 "level": "SUSPECT",
 "model_version": "xgb-paysim-A2-20261216-194846",
 "top_features": [
  {"feature": "amount", "value": 1075642.375, "shap_value": 3.7773194313049316, "direction": "augmente le risque"},
  {"feature": "type", "value": "CASH_OUT", "shap_value": 2.188392162322998, "direction": "augmente le risque"},
  {"feature": "hour_of_day", "value": 9.0, "shap_value": -0.3031690716743469, "direction": "diminue le risque"}
 ]
}
```

(Exemple réel tiré de val : une fausse alerte. SHAP décrit le calcul du modèle, pas la cause de la fraude.)

## 5. Fichiers disponibles dans `ml/reports/`

| Fichier | Contenu |
|---|---|
| `test_results.json` | résultats finaux sur test (AUC-PR, seuils, matrices de confusion) |
| `frozen_selection.json` | modèles et seuils gelés, métriques val |
| `pr_test.png`, `seuils_val_test.png` | courbes précision-rappel ; précision / rappel val vs test |
| `shap_importance_A.png`, `shap_importance_B.png` | importance globale des features |
| `shap_resume_A.png`, `shap_resume_B.png`, `shap_montant_par_type_A.png` | effet de chaque feature |
| `shap_exemples_A.json` | 3 explications : fraude détectée, fausse alerte, fraude manquée |
| `shap_resultats.json` | importances et contrôles SHAP |
| `model_metrics_simulation.json` | exemple de `model_metrics` sur un Gold simulé à partir de val (table 24 h) |
