# Molecule to Target

Prédire l'affinité d'une molécule pour un récepteur biologique connu, à partir de sa seule structure chimique — avant tout test en laboratoire.

**Équipe** : Eloi Pairé, Gabrielle de Rivoire, Karim Tayeb, Ruth Danan — Le Wagon, Data Science & AI, Batch 2376.

---

## 1. Le problème

Développer un médicament, c'est partir de milliers de molécules candidates pour n'en garder qu'une. Les premières étapes consistent à tester, une à une, si une molécule « se fixe » sur un récepteur du corps, et avec quelle force. Ces tests coûtent du temps et de l'argent.

L'idée du projet : apprendre cette relation sur des mesures réelles déjà publiées, puis donner une estimation immédiate pour une molécule qui n'a jamais été testée.

**Formulation exacte** : étant donné une molécule (au format SMILES), un récepteur connu (`target_chembl_id`) et un protocole de mesure (`standard_type`, par exemple Ki ou IC50), prédire le **pChEMBL** — une note d'affinité où plus haut signifie « se fixe mieux ». C'est donc un problème de **régression**.

À noter : le modèle ne découvre pas de nouveaux récepteurs. Il prédit sur des récepteurs présents dans les données d'entraînement ; un récepteur inconnu est explicitement rejeté (« récepteurs hors catalogue »).

## 2. Les données

`drug_target_binding_affinity_telemetry_enriched.csv` — 26 000 mesures d'affinité molécule/récepteur issues de ChEMBL, enrichies de métadonnées (famille de protéine, type d'essai, unités, année de publication…).

Ce sont bien **26 000 mesures**, et non 26 000 molécules distinctes : une même molécule apparaît souvent plusieurs fois, sur plusieurs récepteurs ou avec plusieurs protocoles.

Colonnes utilisées : `canonical_smiles`, `target_chembl_id`, `standard_type`, `pchembl_value` (la cible).

Nettoyage :
1. suppression des lignes sans SMILES ;
2. suppression des colonnes inutiles ;
3. agrégation des mesures en double pour une même paire molécule/récepteur ;
4. écriture de `data/clean_data/dataset_clean.csv`.

## 3. Comment la molécule devient des chiffres

Un modèle ne lit pas un dessin de molécule. Trois entrées sont donc encodées :

| Entrée | Encodage |
|---|---|
| Molécule (SMILES) | **Empreinte de Morgan** (RDKit, `GetMorganGenerator`, rayon 2, 2048 bits) : un vecteur de 2048 cases à 0 ou 1, chaque case indiquant la présence d'un petit fragment chimique |
| Récepteur | one-hot (Random Forest) ou *embedding* de dimension 64 (réseau de neurones) ou moyenne de pChEMBL observée pour ce récepteur (*target encoding*, gradient boosting) |
| Type de mesure | one-hot |

Le type de mesure n'était pas là au départ (voir § 6) : il a été ajouté parce qu'une même molécule n'obtient pas la même valeur selon le protocole de laboratoire.

## 4. Les deux modèles finalistes

### Random Forest — `random_forest_simple.py`
Une forêt de 100 arbres de décision ; chacun pose une suite de questions sur les cases de l'empreinte et sur le récepteur, puis la prédiction est la moyenne des 100 avis.

- Avantages : simple, rapide à entraîner, très stable, directement interprétable.
- Limites : regarde les fragments un par un, et généralise mal sur les récepteurs peu représentés.

### Ensemble de deux modèles — `model.py` / `predict.py`
Moyenne à parts égales (50/50) de deux modèles qui raisonnent différemment :

1. **Réseau dense (Keras)** — l'empreinte passe par des couches 1024 → 128, le récepteur par un *embedding* de 64, le type de mesure par une petite couche dense ; le tout est concaténé puis réduit à une valeur. Perte MSE, optimiseur Adam (5e-4).
2. **HistGradientBoostingRegressor** — part de la moyenne d'affinité déjà observée pour ce récepteur, puis corrige à partir de l'empreinte et du type de mesure.

Comme les deux modèles ne se trompent pas de la même façon, leurs erreurs se compensent en partie.

## 5. Résultats et arbitrage

MAE et RMSE sont exprimées en **points de pChEMBL** ; plus bas est meilleur. R² est la part des écarts d'affinité expliquée par le modèle ; plus haut est meilleur.

| Modèle | MAE | R² |
|---|---|---|
| **Ensemble : réseau dense + HistGradientBoosting** | **0,54** | **0,70** |
| Random Forest + type de mesure | 0,602 | 0,642 |
| Random Forest | 0,615 | 0,626 |
| Conv1D | 0,635 | — |
| HistGradientBoosting seul | 0,718 | 0,537 |
| GRU | 0,734 | — |
| ExtraTrees | 0,756 | 0,382 |
| Régression linéaire | 0,796 | 0,419 |
| XGBoost | 0,856 | 0,386 |

**Choix retenu : l'ensemble des deux modèles.** Il se trompe d'environ 10 % de moins que le Random Forest et explique 70 % des écarts contre 64 %. Surtout, il aborde le problème sous deux angles complémentaires : la structure de la molécule d'un côté, l'historique du récepteur de l'autre.

### Limite connue sur l'évaluation

Les deux modèles ne sont **pas évalués avec le même protocole de découpage** :

- le Random Forest utilise un `GroupShuffleSplit` groupé par molécule (test_size 0,2) : aucune molécule du jeu de test n'apparaît à l'entraînement ;
- l'ensemble utilise un `train_test_split` aléatoire (test_size 0,2, random_state 42) : une même molécule peut se retrouver des deux côtés, sur des récepteurs différents.

Le découpage groupé est plus exigeant. Les scores ci-dessus ne sont donc **pas strictement comparables**, et l'écart réel entre les deux modèles est probablement plus faible qu'il n'y paraît. Réévaluer les deux sur un découpage commun groupé par molécule est la prochaine étape identifiée.

## 6. Problèmes rencontrés

- **La question de départ était mal posée.** Nous cherchions d'abord à prédire la *famille* de récepteur sur laquelle une molécule se fixerait. Trop vague, et peu utile en pratique. Nous sommes passés à la prédiction d'une affinité chiffrée sur un récepteur donné.
- **Il manquait une entrée.** Avec seulement la molécule et le récepteur, le modèle plafonnait, car les valeurs de la base mélangent plusieurs protocoles de mesure. L'ajout de `standard_type` a fait gagner environ 0,013 point de MAE au Random Forest.
- **Beaucoup de modèles testés sans succès** : régression linéaire, XGBoost, ExtraTrees, HistGradientBoosting seul, et deux architectures séquentielles sur le texte SMILES (Conv1D, GRU). Tous se trompaient davantage que les deux finalistes.

## 7. Organisation du code

```
molecule_to_target/
├── data/                   # Dossier des données (brutes et nettoyées)
├── models/                 # Dossier de sauvegarde des modèles entraînés
├── notebooks/              # Notebooks Jupyter pour l'exploration
├── src/
│   └── molecule_to_target/ # Code source principal de l'application
│       ├── __init__.py
│       ├── params.py                 # Configuration et hyperparamètres
│       ├── registry.py               # Gestion des modèles et des versions
│       │
│       ├── cleaning.py               # Nettoyage de base des données
│       ├── cleaning_final.py         # Nettoyage final et préparation
│       ├── datacleaning.py           # Fonctions spécifiques de traitement des données
│       ├── preprocess.py             # Pipeline de préprocessing
│       ├── split_functions.py        # Fonctions pour diviser train/test/val
│       ├── oversampling.py           # Gestion du déséquilibre de classes
│       │
│       ├── model.py                  # Architecture et définition du modèle
│       ├── model_mgt.py              # Entraînement et gestion du cycle de vie
│       ├── models_dico.py            # Dictionnaire des modèles disponibles
│       ├── random_forest_simple.py   # Modèle baseline (Random Forest)
│       │
│       ├── predict.py                # Logique d'inférence (prédictions)
│       └── requests_api.py           # Appels API et intégration frontend
│
├── .env                    # Variables d'environnement (secrets)
├── .env.sample             # Exemple de fichier .env pour les nouveaux devs
├── .gitignore
├── .python-version         # Version de Python requise
├── Dockerfile              # Configuration pour la conteneurisation
├── Makefile                # Raccourcis de commandes (ex: make run)
├── pyproject.toml          # Dépendances et configuration du projet
└── README.md               # Documentation du projet
```

## 8. Comment lancer

Prérequis : Python, `pandas`, `numpy`, `scikit-learn`, `tensorflow`/`keras`, `rdkit`, `joblib`.

```bash
# 1. Nettoyer les données brutes
python -m molecule_to_target.main

# 2. Entraîner le Random Forest
python -m molecule_to_target.random_forest_simple

# 3. Entraîner l'ensemble des deux modèles
python -m molecule_to_target.model
```

Prédire pour une nouvelle molécule :

```python
from molecule_to_target.predict import charger_artefacts, predire_affinite

artefacts = charger_artefacts()
predire_affinite(
    smiles=["CC(=O)Nc1ccc(O)cc1"],      # paracétamol
    recepteurs=["CHEMBL204"],            # un récepteur présent à l'entraînement
    types_mesure=["Ki"],
    artefacts=artefacts,
)
```

La fonction lève une erreur explicite si le SMILES est invalide ou si le récepteur n'est pas au catalogue.

## 9. Application

Une application web Streamlit est disponible : on colle un SMILES, on choisit le récepteur et le type de mesure, et le score d'affinité prédit s'affiche en quelques secondes.
**https://moleculetotarget-front-hiycsf8xqw75ngxewdgjhr.streamlit.app/**

## 10. Prochaines étapes

1. Réévaluer les deux modèles sur un découpage commun groupé par molécule.
2. Élargir le catalogue de récepteurs, et traiter proprement les récepteurs peu représentés.
3. Donner un intervalle de confiance avec la prédiction, plutôt qu'une valeur seule.
