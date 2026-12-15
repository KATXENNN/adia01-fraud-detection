# Baseline : Régression logistique + Random Forest

Train : échantillon stratifié de 1,000,000 lignes (0.082 % de fraude) · validation et test complets (954 393 lignes chacun), découpage chronologique.
Seuil = celui qui maximise le F1 sur la validation, appliqué tel quel au test. Ré-échantillonnage au ratio 1:10, sur le train uniquement.

Deux jeux de features : `full` = features partagées de `streaming/features.py` (soldes + incohérences de solde) ; `no_balance` = montant, heure, type, is_flagged_fraud seulement.

| Run | AUC-PR val | AUC-PR test | ROC-AUC test | Seuil | Precision test | Recall test | F1 test | F1 test @0,5 | Recall test @P≥0,9 | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| rf_class_weight | 1.000 | 1.000 | 1.000 | 0.859 | 1.000 | 0.993 | 0.996 | 1.000 | 1.000 | 63 |
| rf_undersample | 1.000 | 1.000 | 1.000 | 0.849 | 1.000 | 0.990 | 0.995 | 0.997 | 1.000 | 1 |
| rf_smote | 1.000 | 1.000 | 1.000 | 0.870 | 1.000 | 0.993 | 0.996 | 0.998 | 1.000 | 64 |
| rf_none | 1.000 | 1.000 | 1.000 | 0.834 | 1.000 | 0.990 | 0.995 | 0.997 | 1.000 | 54 |
| lr_undersample | 1.000 | 0.998 | 1.000 | 0.869 | 0.999 | 0.976 | 0.987 | 0.992 | 0.998 | 0 |
| lr_none | 1.000 | 0.997 | 0.999 | 0.487 | 0.999 | 0.974 | 0.986 | 0.985 | 0.997 | 2 |
| lr_class_weight | 0.998 | 0.998 | 1.000 | 0.995 | 0.999 | 0.953 | 0.975 | 0.903 | 0.998 | 5 |
| lr_smote | 0.996 | 0.996 | 0.999 | 0.934 | 0.995 | 0.965 | 0.980 | 0.966 | 0.995 | 3 |
| rf_undersample_no_balance | 0.337 | 0.389 | 0.942 | 0.863 | 0.638 | 0.341 | 0.444 | 0.273 | 0.106 | 1 |
| rf_none_no_balance | 0.278 | 0.390 | 0.903 | 0.232 | 0.687 | 0.321 | 0.437 | 0.317 | 0.207 | 43 |
| rf_class_weight_no_balance | 0.255 | 0.369 | 0.900 | 0.765 | 0.727 | 0.302 | 0.427 | 0.362 | 0.202 | 44 |
| rf_smote_no_balance | 0.212 | 0.339 | 0.904 | 0.848 | 0.817 | 0.217 | 0.343 | 0.404 | 0.131 | 52 |
| lr_none_no_balance | 0.029 | 0.127 | 0.912 | 0.028 | 0.340 | 0.123 | 0.181 | 0.006 | 0.004 | 19 |
| lr_class_weight_no_balance | 0.028 | 0.107 | 0.914 | 0.967 | 0.406 | 0.094 | 0.153 | 0.034 | 0.004 | 3 |
| lr_smote_no_balance | 0.028 | 0.114 | 0.915 | 0.579 | 0.326 | 0.168 | 0.222 | 0.231 | 0.004 | 2 |
| lr_undersample_no_balance | 0.028 | 0.114 | 0.915 | 0.674 | 0.326 | 0.164 | 0.218 | 0.191 | 0.004 | 0 |

![PR test full](figures/baseline_pr_test_full.png)
![PR test no_balance](figures/baseline_pr_test_no_balance.png)

Généré par `python -m ml.baseline.train_baseline` (runs dans MLflow, expérience `baseline-hamza`).

## Analyse

- **Features `full` (soldes inclus)** : AUC-PR ≈ 1,000 pour la Random Forest, 0,996 à 0,998 pour la régression
  logistique, quel que soit le traitement du déséquilibre. Les incohérences de solde de PaySim
  (`error_balance_*`, compte vidé) séparent presque parfaitement les classes (voir le notebook EDA, section 5).
  C'est un artefact du simulateur : ces chiffres ne montrent pas la difficulté réelle du problème.
- **Features `no_balance`** : référence honnête. RF : AUC-PR test 0,34 à 0,39 ; LR : 0,11 à 0,13
  (pour un taux de fraude de 0,42 % sur le test). Le meilleur compromis est `rf_undersample_no_balance`
  (meilleure AUC-PR val, F1 test 0,44, entraînement en 1 s).
- **Déséquilibre** : avec des arbres, `class_weight` et SMOTE n'améliorent pas l'AUC-PR ; le sous-échantillonnage
  donne des résultats équivalents en entraînant ~50× plus vite. SMOTE dégrade même le cas `no_balance`
  (exemples synthétiques interpolés peu réalistes). Ces traitements déplacent surtout les probabilités, d'où
  l'importance de **choisir le seuil sur la validation** et non de garder 0,5 (cf. colonne F1 @0,5).
- **Glissement de prior** : le taux de fraude passe de 0,06 % (val) à 0,42 % (test), d'où un AUC-PR test plus
  élevé que val pour un même modèle. Un seuil fixé sur val reste valable en rang mais sa précision/rappel réels
  varieront dans le flux : à surveiller dans le monitoring.
- **Pour Youssef** (XGBoost / LightGBM) : la référence à battre est `rf_*_no_balance` si l'on veut un modèle qui
  ne dépend pas des artefacts de solde ; avec les features complètes, la marge de progression est quasi nulle.
