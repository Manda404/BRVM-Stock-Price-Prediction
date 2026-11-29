# BRVM Market Forecasting

Dashboard d’analyse des cours de Coris Bank à la BRVM, inspiré du projet
NVIDIA Market Observatory de Manda Surel. Cette première étape est descriptive :
un laboratoire de forecasting permet désormais de comparer cinq modèles. Le thème, les cartes, les graphiques
et la mise en page reprennent le style du dashboard NVIDIA.

## Lancer le dashboard

Prérequis : Python 3.12 à 3.14 et Poetry 2.x.

```bash
poetry install
poetry run streamlit run brvm_dashboard.py
```

Ouvrir l’adresse affichée dans le terminal, généralement http://localhost:8501.
Le dashboard fonctionne avec le CSV local, sans téléchargement de cours.

## Comprendre les fichiers

Dans le projet NVIDIA, `nvidia_dashboard.py` est le programme qui construit la
page et ses graphiques. Ce n’est pas un fichier de données : on le lance avec
Streamlit pour afficher l’application dans le navigateur.

Ici, son équivalent est **`brvm_dashboard.py`**. Les calculs et la lecture du CSV
sont dans **`market_analysis.py`**, pour pouvoir les vérifier séparément.

```text
.
├── brvm_dashboard.py        # Interface et graphiques
├── market_analysis.py       # Nettoyage et indicateurs
├── data/coris-bank.csv      # Données fournies
├── tests/test_analysis.py   # Vérifications des calculs
├── .streamlit/config.toml   # Thème par défaut
├── pyproject.toml           # Dépendances Poetry
├── poetry.lock              # Versions reproductibles
└── poetry.toml              # Environnement local .venv
```

## Parcours d’analyse

La **Vue investisseur** conserve le style NVIDIA et met en avant cinq repères :
dernier cours et dernière variation, performance depuis janvier, performance de
la sélection, repli actuel sous le sommet de la sélection et pire repli.

Le cours et les volumes sont alignés sur deux panneaux d’un même graphique.
Deux graphiques présentent ensuite les performances mensuelles et les baisses
depuis les sommets. Un bloc compact affiche la volatilité récente, le volume
médian récent et le ratio d’activité par rapport à la période précédente.

Les nouveaux repères complètent cette lecture : performances à 1, 3 et 6 mois,
évolution de la volatilité sur 20 variations, durée de la baisse en cours et
plus longue période sans retrouver un sommet.

L’onglet **Analyse détaillée** contient l’histogramme des variations, les
statistiques de période, les meilleures et pires variations datées, la position
du cours dans son intervalle récent, les références des horizons et la liste
des épisodes de baisse. L’onglet **Prévision** conserve la référence naïve glissante à un pas.
Le quatrième onglet, **Machine learning**, entraîne quatre modèles locaux, évalue Chronos préentraîné et compare leurs
prévisions multi-pas à origine fixe. Les deux protocoles sont distincts. Après le calcul, une seconde vue complète reprend les segments réels train/validation/test et superpose les prévisions aux seules dates du test. Un sélecteur permet de comparer un ou plusieurs modèles.

### Références de calcul

- Les dates sont inclusives. La performance et les replis portent sur la sélection.
- « Depuis janvier » compare le dernier cours sélectionné au dernier cours disponible de l’année précédente, même si le filtre de début est plus récent. Sans cette référence, la valeur reste indisponible.
- Les moyennes mobiles du cours et du volume utilisent l’historique antérieur au filtre de début, sans dépasser la date affichée.
- La volatilité récente utilise les 20 dernières variations (21 cours requis) jusqu’à la dernière observation sélectionnée. Elle est annualisée avec la convention choisie, 252 par défaut.
- L’activité récente est le rapport des volumes médians de deux fenêtres disjointes de 20 observations. Les 40 volumes doivent être valides et la médiane de référence strictement positive. Ce ratio ne mesure pas le coût ni la garantie d’exécution d’un ordre.
- Le volume médian récent nécessite 20 volumes valides. Les fenêtres incomplètes restent indisponibles.
- Les horizons 1/3/6 mois sont calendaires, calculés à la dernière observation sélectionnée avec l’historique antérieur au filtre de début. La référence est le dernier cours à ou avant la date cible, au maximum 7 jours avant celle-ci. Sans référence admissible, l’horizon est indisponible.
- La courbe de volatilité glissante utilise 20 variations à chaque date (21 cours nécessaires), sans observations futures.
- Un épisode de baisse part du dernier sommet égalé et se termine au premier cours qui retrouve ou dépasse ce niveau. La durée est mesurée en jours calendaires, du sommet à sa récupération ou à la fin de la sélection si la baisse continue. Les épisodes antérieurs au filtre sont inconnus. Les dates de sommet, creux et fin ainsi que le statut sont consultables dans l’analyse détaillée.
- Les meilleures et pires variations portent sur deux observations valides consécutives de la sélection. Elles peuvent couvrir plusieurs jours.
- La position du cours vaut `100 × (dernier cours − minimum) / (maximum − minimum)` sur les 6 derniers mois calendaires disponibles jusqu’à la date de fin. Les dates de couverture sont affichées ; un intervalle partiel n’est pas présenté comme six mois complets. Un cours constant rend cette position indisponible.
- Le temps depuis le sommet est exprimé en jours calendaires, du dernier plus haut de la sélection à la dernière observation sélectionnée.

## Sauvegarde de la version précédente

Le dossier `version/v1_2026-10-22/` contient un instantané autonome de l’ancienne
version : interface, calculs, données, thème, tests et dépendances verrouillées.
Les empreintes SHA-256 figurent dans `snapshot.json`. L’environnement `.venv`
n’est pas copié. Voir `RESTAURATION.txt` pour lancer cette version.

Le dossier `version/v2_2026-10-22_avant_enrichissement/` conserve également la
version investisseur avant l’ajout des horizons, durées et mesures détaillées.

## Données et limites

Le CSV utilise `;`, avec les colonnes `DateTime`, `CORIS BANK (FCFA)` et `Volume`.
Les dates ou cours invalides/non positifs sont exclus et comptés à l’écran.
Les volumes invalides restent manquants. Les dates dupliquées sont bloquantes.
Les colonnes vides sont ignorées ; aucun cours ni aucune date ne sont interpolés.

Rendement : `cours / cours précédent − 1`, entre observations valides successives.
Volatilité : écart-type échantillonnal des rendements × racine du nombre de séances
annuelles choisi. Drawdown : `100 × (cours / maximum cumulé − 1)` dans la sélection.
Les variations mensuelles comparent les derniers cours disponibles des mois
consécutifs ; le premier mois n’a pas de référence et le dernier peut être partiel.

La provenance du fichier, l’unité exacte des volumes et les ajustements pour
opérations sur titres restent à documenter. Les cours sont affichés tels que
fournis. La performance exclut les dividendes. Aucun indice BRVM comparable n’est
fourni : il n’y a donc pas encore de mesure de surperformance du marché.

## Dépendances ciblées

Dix dépendances directes : **pandas**, **Streamlit**, **Plotly**, **NumPy**,
**statsmodels**, **CatBoost**, **chronos-forecasting**, **PyTorch**, **PyYAML** et **Loguru**. NumPy, déjà installé indirectement, est
maintenant déclaré directement car le package de forecasting l’utilise.
PyTorch est requis pour Chronos. Aucun notebook ni service payant n’est requis.

## Vérifications

```bash
poetry check --lock
poetry run python -m unittest discover -s tests
```

Auteur : Manda Surel.

La référence naïve prédit chaque cours par le cours précédent. Elle est évaluée
à partir de 10 observations, sur `ceil(20 % × nombre d’observations)` dates finales.
Les cours réellement observés sont intégrés au fur et à mesure : il s’agit d’une
évaluation glissante à un pas, pas d’une prévision de toute la période en une fois.
MAE = moyenne des erreurs absolues ; RMSE = racine de la moyenne des erreurs au carré.


## Laboratoire de machine learning et forecasting

Dans le quatrième onglet, choisir les proportions de validation/test, les
hyperparamètres et l’horizon futur, puis cliquer sur **Entraîner les modèles et évaluer Chronos**. Par défaut, les 250 cours valides sont découpés en **150 train,
50 validation et 50 test**, dans l’ordre chronologique. La période de la barre
latérale détermine les données de l’expérience. Un historique trop court bloque
l’entraînement avec un message explicite.

### Modèles retenus et sources

Il n’existe pas de meilleur algorithme universel. Le choix privilégie des familles
complémentaires et une complexité compatible avec ce petit historique :

- [ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html) : modèle statistique autorégressif intégré à moyenne mobile ; ordres p/d/q réglables. Les cours sont logarithmés et normalisés sur le seul train pour stabiliser l’optimisation.
- [Holt amorti](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.Holt.html) : lissage exponentiel du niveau et de la tendance, amortissement réglable.
- [Theta](https://www.statsmodels.org/stable/generated/statsmodels.tsa.forecasting.theta.ThetaModel.html) : approche de forecasting associant lissage et tendance, coefficient Theta réglable. Aucune saisonnalité n’est imposée.
- [CatBoost avec retards](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor) : CatBoostRegressor apprend les variations logarithmiques à partir de leurs retards. La prévision récursive réutilise les variations prédites, jamais les cours futurs réels. Retards, itérations, profondeur, régularisation L2 et taux d’apprentissage réglables. Le paramètre `has_time=True` préserve l’ordre des observations et aucun jeu de test n’est fourni à l’ajustement. L’arrêt anticipé est désactivé. L’entraînement CPU utilise le nombre de threads configuré (deux par défaut) et ne crée pas de dossier `catboost_info`.

Trois modèles sont statistiques, CatBoost relève du machine learning et Chronos est un modèle de forecasting préentraîné.
Tous prédisent les cours en FCFA et utilisent uniquement la série du cours.
La transformation logarithmique garantit la positivité des prévisions finies ;
l’exponentiation fournit des estimations ponctuelles, sans correction du biais
logarithmique ni garantie sur leur distribution.

### Protocole temporel

1. Ajuster les modèles sur le train ; prévoir toute la validation depuis sa frontière.
2. Retenir la plus faible MAE de validation, référence naïve constante incluse.
3. Réajuster chaque modèle sur train + validation ; prévoir tout le test depuis sa frontière.
4. Comparer MAE, RMSE, MAPE, MASE et biais sur les mêmes observations. Le classement sur le test est descriptif : il ne remplace pas le choix de validation.
5. Après l’évaluation, réajuster séparément sur toute la série pour projeter les prochains pas.

Aucun mélange, interpolation de cours ou variable future n’est utilisé. Les
horizons sont des **observations**, pas un calendrier BRVM reconstruit. Le naïf
constant conserve le dernier cours de chaque train sur tout le bloc prévu.
Il diffère du naïf à un pas de l’onglet Prévision, qui reçoit chaque nouveau cours.
La MASE utilise la variation absolue moyenne du train de chaque phase ; son seuil
1 n’est pas la mesure de victoire sur le naïf multi-pas, comparé séparément.

Le test ne sert pas à optimiser automatiquement les hyperparamètres. Consulter
répétitivement son score pour régler le modèle le transformerait en validation.
Une conclusion solide nécessitera davantage d’historique, une validation sur
plusieurs origines et une nouvelle période finale indépendante.

### Visualisations et traçabilité

L’onglet montre le split, les scores, les trajectoires observées/prédites, les
erreurs datées et la MAE cumulée face au naïf. Les projections futures sont
séparées et ne disposent pas de vérité terrain ni d’intervalle calibré.
Les non-convergences et avertissements sont consignés ; un modèle en échec n’est
pas remplacé par un autre. Les résultats restent en session et sont masqués si
les données ou hyperparamètres changent, jusqu’à un nouvel entraînement.

Chaque clic exporte les prévisions de validation/test, les scores, projections,
logs et métadonnées dans `artifacts/forecasting/<identifiant>/`, exclu de Git.
Les métadonnées comprennent les paramètres, la graine, les dates des splits,
l’empreinte du jeu de données et les versions des bibliothèques. Les modèles locaux ajustés ne sont pas sérialisés ; ils sont reconstruits à chaque expérience. Les poids préentraînés de Chronos sont mis en cache séparément.

```text
brvm_forecasting/
├── __init__.py
├── __main__.py                  # Commande d’entraînement
├── config/
│   ├── settings.py              # Configuration de forecasting typée, issue du YAML
│   ├── project.py               # Contrat des données, chemins et ressources
│   ├── paths.py                 # Résolution centralisée des chemins
│   └── io.py                    # Chargement YAML sûr et strict
├── data/
│   ├── loading.py               # Chargement et validation du CSV
│   └── splitting.py             # Train / validation / test chronologiques
├── features/
│   └── lags.py                  # Variables retardées, sans cible future
├── models/
│   ├── arima.py                 # ARIMA
│   ├── holt.py                  # Holt amorti
│   ├── theta.py                 # Theta
│   ├── catboost.py              # CatBoostRegressor
│   ├── chronos.py               # BaseChronosPipeline, poids chargés à la demande
│   ├── recursive.py             # Prévisions récursives multi-pas
│   └── registry.py              # Interface commune et contrôle des sorties
├── training/
│   ├── experiment.py            # Orchestration des expériences
│   └── result.py                # Contrat typé des résultats
├── evaluation/
│   └── metrics.py               # MAE, RMSE, MAPE, MASE et biais
├── visualization/
│   ├── dashboard.py             # Orchestration des interactions
│   ├── forms.py                 # Formulaire initialisé depuis le YAML
│   ├── reporting.py             # Scores, diagnostics, projections et exports
│   └── charts.py                # Split réel et superposition du test prédit
└── tracking/
    ├── fingerprint.py           # Empreinte du jeu de données
    ├── environment.py           # Versions logicielles, collecte tolérante
    └── artifacts.py             # Exports CSV / JSON et versions
```

Chaque sous-dossier Python contient un `__init__.py`. Les données sources restent
à la racine dans `data/`, les résultats générés dans `artifacts/forecasting/` et
les tests dans `tests/` : ils ne sont pas mélangés au code du package.

Les couches de calcul ne dépendent pas de Streamlit. L’interface appelle
l’orchestrateur d’entraînement ; celui-ci utilise les données, les variables, les
modèles et les métriques. La traçabilité conserve les paramètres et résultats.
Le chargement du CSV appartient à `data/loading.py`. L’analyse descriptive conserve ses noms historiques dans `market_analysis.py`.

Après la réorganisation des modules en packages, redémarrer un serveur Streamlit
déjà ouvert pour purger les anciens modules en mémoire (`Ctrl+C`, puis relancer
`poetry run streamlit run brvm_dashboard.py`).

Exécution sans dashboard :

```bash
poetry run python -m brvm_forecasting
# Exemple sans téléchargement de poids
poetry run python -m brvm_forecasting --config configs/local_models.yaml
```

La version précédant cet ajout est conservée dans
`version/v3_2026-10-22_avant_machine_learning/`, avec son verrou Poetry.

La structure précédente est conservée dans
`version/v4_2026-10-22_avant_reorganisation_ds/`.

La version avec HistGradientBoostingRegressor est conservée dans
`version/v5_2026-10-22_avant_catboost/`.


## Chronos-Bolt et comparaison visuelle

Le cinquième modèle est [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny),
chargé avec `from chronos import BaseChronosPipeline`. Son utilisation est activée
par défaut et peut être désactivée dans l’interface (`use_chronos=false` dans un
fichier YAML de configuration CLI). Le contexte maximal est réglable de 32 à
2048 observations, 256 par défaut ; seul l’historique disponible avant le bloc
prévu est transmis. Les cours sont logarithmés et la médiane prédite est
reconvertie en FCFA. Les poids sont utilisés en **zero-shot**, sans fine-tuning.

Le premier lancement exige une connexion Internet pour télécharger les poids
dans `.cache/chronos/`, exclu de Git. Ils sont ensuite réutilisés en mémoire et
sur disque. L’exécution utilise le CPU et les threads configurés dans `project.yaml`. Les métadonnées indiquent
le checkpoint et sa révision résolue, si fournie par la bibliothèque. La configuration de référence fige désormais la révision du modèle. Il est
possible de fixer `chronos_revision` à une révision précise dans le YAML CLI.

Le téléchargement concerne uniquement les poids publics : la série est traitée
localement, sans envoi des cours à une API d’inférence. Une indisponibilité des
poids est signalée dans le journal et ne produit pas de fausse courbe Chronos.
Les horizons supérieurs à l’horizon natif de Bolt utilisent l’extension fournie
par la bibliothèque et peuvent dégrader la précision. Aucun intervalle calibré
n’est présenté : seule la médiane est comparée aux autres modèles.

Deux graphiques distincts sont disponibles :

1. **Avant entraînement** : cours réels segmentés en train, validation et test.
2. **Après entraînement** : même historique réel, mêmes frontières, avec les
   prédictions superposées au test réel. Les prévisions commencent exactement à
   la première date du test, sans courbe ajustée artificiellement sur le train.

La vue zoomée du test et de la validation, les erreurs et les projections restent
consultables. Chronos est évalué sur les mêmes observations que les autres
modèles. L’absence de fuite dans notre protocole ne permet pas de certifier
l’absence de recouvrement avec les données du préentraînement externe.

La version précédant cet ajout est conservée dans
`version/v6_2026-10-22_avant_chronos/`.


## Configuration et qualité du code

Les paramètres sont désormais définis dans des fichiers YAML :

- `configs/project.yaml` : schéma du CSV, données, dossiers d’export et cache, threads CPU ;
- `configs/forecasting.yaml` : paramètres de référence des modèles et découpages ;
- `configs/local_models.yaml` : exemple de surcharge partielle désactivant Chronos.

Les chemins relatifs sont résolus depuis la racine du projet, pas depuis le
répertoire courant. La racine peut être remplacée par `BRVM_PROJECT_ROOT` et la
configuration de projet par `BRVM_PROJECT_CONFIG` ou `--project-config` en CLI.
Les paramètres inconnus, types erronés et clés YAML dupliquées sont rejetés.

```bash
poetry install --with dev
poetry run python -m brvm_forecasting --config configs/local_models.yaml
make format
make check
```

Les modifications du formulaire restent propres à l’expérience et ne réécrivent
pas le YAML de référence. Chaque run exporte `configuration.yaml` avec les valeurs
résolues, en complément des métadonnées et des tables de résultats.

Black et Ruff appartiennent au groupe de développement optionnel. Pour préparer
uniquement l’environnement d’exécution : `poetry install --only main`.

L’[architecture détaillée](docs/architecture.md) décrit les responsabilités des
modules, les contrats de données, le protocole scientifique et les vérifications.
La version antérieure est sauvegardée dans
`version/v7_2026-10-22_avant_configuration_yaml/`.


## Journalisation Loguru

Le journal de l’application est créé automatiquement dans
`logs/BRVM-Stock-Price-Prediction.log`, indépendamment du dossier de lancement.
Les réglages sont dans `configs/logging.yaml` : niveau DEBUG dans le fichier,
console INFO, fuseau `Africa/Douala`, rotation à 10 Mo, conservation des archives
pendant 14 jours et compression gzip.

Le dashboard et la CLI utilisent la même configuration. Le chargement des données,
les exclusions, les filtres du dashboard, les entraînements, les scores par bloc,
les avertissements, les exceptions et les exports sont journalisés. Chaque
expérience reçoit un identifiant `run_id`, également enregistré dans ses
métadonnées. Les messages du logging standard et les warnings sont relayés vers
Loguru. Les variables locales ne sont pas incluses dans les traces d’exception.

L’initialisation est idempotente pour éviter les doublons lors des reruns
Streamlit. Les journaux et leurs archives sont exclus de Git. La version
précédente est conservée dans `version/v9_2026-10-22_avant_loguru/`.

```bash
tail -f logs/BRVM-Stock-Price-Prediction.log
```
