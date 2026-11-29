# Architecture du laboratoire BRVM

Le package sépare la configuration, les données, les modèles et leur évaluation.
L’interface Streamlit appelle le même pipeline que la ligne de commande ; elle ne
réimplémente pas les calculs. Les configurations et résultats d’une expérience
sont conservés pour permettre sa reproduction.

## 1. Configuration : valeurs externes, contrats Python

| Fichier | Responsabilité |
|---|---|
| `configs/project.yaml` | Schéma CSV, chemins des données, exports et cache, nombre de threads CPU |
| `configs/forecasting.yaml` | Paramètres de référence des splits, algorithmes, horizon et graine |
| `configs/logging.yaml` | Fichier journal, niveaux, fuseau, rotation, rétention et compression |
| `configs/local_models.yaml` | Surcharge minimale désactivant Chronos pour une exécution sans téléchargement |
| `config/io.py` | Chargement YAML sûr, refus des clés dupliquées et des constructions Python |
| `config/paths.py` | Racine unique et résolution des chemins |
| `config/project.py` | Validation du contrat des données et des ressources |
| `config/settings.py` | Configuration immuable de forecasting et validation des hyperparamètres |

`ForecastConfig` conserve des champs typés ; leurs valeurs par défaut proviennent
de `forecasting.yaml`, et non d’une deuxième liste de valeurs codées en Python.
`ForecastConfig.from_yaml(path)` applique une surcharge partielle puis contrôle
les types, les bornes et les noms de paramètres. Une faute telle que `depht` est
rejetée au lieu d’être ignorée. Les booléens ne sont pas acceptés comme entiers,
et les valeurs `NaN` ou infinies sont refusées.

L’interface initialise ses contrôles depuis cette configuration. Les modifications
réalisées dans le navigateur ne réécrivent pas les fichiers YAML : elles forment
une configuration d’expérience, conservée avec les résultats.

Le checkpoint Chronos et sa révision sont eux aussi dans le YAML ; la révision
de référence est figée. Le nombre maximal d’itérations ARIMA est configurable.

Les limites de validité et les contrats de types restent dans le code : ce sont
des règles de validation, pas des valeurs d’expérience à externaliser.

## 2. Chemins et portabilité

Les chemins des fichiers YAML sont relatifs à la racine du projet, y compris
lorsque le fichier de configuration est placé ailleurs. La racine est découverte
par `pyproject.toml`. `BRVM_PROJECT_ROOT` permet de la remplacer explicitement ;
`BRVM_PROJECT_CONFIG` permet de sélectionner un autre fichier de projet.

Un chemin absolu fourni explicitement par l’utilisateur reste accepté. Aucun
chemin propre à une machine n’est écrit dans les modules métier. Les chemins
absolus présents dans les métadonnées sont des chemins **résolus à l’exécution**,
pour identifier les fichiers effectivement utilisés.

Les fonctions reçoivent des données ou des objets de configuration. Les modèles
reçoivent notamment `ProjectSettings` depuis le pipeline : un fichier de projet
personnalisé contrôle réellement les threads CPU et le cache, et pas uniquement
le chemin du CSV. Le chargement du module `data.loading` ne lit pas de CSV.

## 3. Données et variables

`data/loading.py` vérifie les colonnes configurées et renvoie un DataFrame indexé
par date, accompagné d’un `QualityReport` typé. Les cours absents, infinis ou non
positifs sont exclus et comptés. Les volumes invalides restent manquants. Les
dates dupliquées sont bloquantes. Aucun cours n’est interpolé.

`data/splitting.py` contrôle l’ordre et l’unicité des dates puis produit trois
blocs contigus. Les minimums de taille protègent les ajustements sur des blocs
manifestement insuffisants. Les horizons sont exprimés en observations valides,
pas en séances BRVM garanties par un calendrier de marché.

`features/lags.py` construit les retards des variations logarithmiques. La cible
suit toujours les variables qui la prédisent. `models/recursive.py` réalise
l’inférence multi-pas en réinjectant les variations prédites, sans utiliser les
valeurs réelles du bloc à prévoir.

## 4. Modèles et orchestration

Chaque modèle a son adaptateur dans `models/`. `registry.py` fournit une interface
commune, capture les avertissements et vérifie que les prévisions constituent un
vecteur de la bonne longueur, fini et positif.

- **ARIMA** utilise des log-cours normalisés avec le seul historique d’ajustement.
- **Holt** extrapole une tendance amortie sur les log-cours.
- **Theta** combine lissage et tendance sans saisonnalité annuelle imposée.
- **CatBoost** apprend les variations retardées et les projette récursivement.
- **Chronos** charge des poids préentraînés et prévoit sans fine-tuning.

Le téléchargement de Chronos reste différé jusqu’à son évaluation. Un échec de
chargement est signalé ; il n’est pas remplacé par une courbe simulée. Une erreur
attendue sur un modèle est consignée dans le journal ; les autres modèles peuvent
continuer. Les résultats restent donc inspectables même en cas d’échec partiel.

`training/experiment.py` orchestre les étapes et retourne un `ExperimentResult`
défini dans `training/result.py`. Il ne dépend pas de Streamlit.

## 5. Protocole scientifique

1. Définir les paramètres avant l’expérience.
2. Ajuster les modèles locaux sur le train ; fournir ce même passé à Chronos.
3. Prévoir toute la validation depuis sa frontière, sans injecter ses cours réels.
4. Sélectionner la plus faible MAE de validation, naïf constant compris.
5. Réajuster les modèles locaux sur train + validation ; fournir ce contexte à Chronos.
6. Prévoir tout le test sans réinjecter ses cibles et calculer les erreurs.
7. Réajuster séparément sur toutes les données pour les projections futures.

Le tableau de test compare les algorithmes mais ne change pas automatiquement le
choix de validation. Modifier les paramètres après lecture répétée du test réduit
son indépendance : une nouvelle période finale inédite est alors nécessaire.

`evaluation/metrics.py` calcule MAE, RMSE, MAPE, MASE et biais. Les dimensions et
valeurs des vecteurs sont contrôlées pour éviter un broadcasting silencieux.
Le dénominateur de la MASE provient uniquement du train correspondant. Un train
constant rend la MASE indisponible. Les erreurs ne sont pas des rendements de
stratégie et n’intègrent ni frais, ni dividendes, ni liquidité.

## 6. Visualisation et traçabilité

`visualization/dashboard.py` coordonne les interactions et conserve les résultats
en session. `forms.py` construit la configuration ; `charts.py` construit les
figures ; `reporting.py` présente les scores, erreurs, projections et exports.
Un changement des données ou de la configuration de projet invalide les anciens
résultats affichés jusqu’au prochain calcul.

`tracking/fingerprint.py` calcule l’empreinte des dates et cours utilisés.
`tracking/environment.py` collecte les versions des distributions utilisées. Une
métadonnée absente est enregistrée comme `null` avec un avertissement, sans
bloquer la sauvegarde des résultats.
`tracking/artifacts.py` écrit, dans un répertoire unique :

- les prévisions de validation et de test, alignées sur leurs dates ;
- les scores, projections et messages des modèles ;
- `metadata.json`, avec splits, paramètres, provenance et versions des bibliothèques ;
- `configuration.yaml`, instantané des configurations de projet et de forecasting résolues.

Les modèles ajustés ne sont pas sérialisés. L’expérience doit être relancée pour
les reconstruire. Les sources CSV doivent être conservées : une empreinte permet
de vérifier leur identité, mais ne remplace pas les données elles-mêmes.

## 7. Qualité du code

**Black** est le seul formateur. **Ruff** contrôle les imports, erreurs courantes
et docstrings. Tous les paramètres et retours des fonctions du package portent
des annotations ; les docstrings décrivent leur objectif en quelques lignes.
Un test protège également ce contrat de documentation.

```bash
poetry install --with dev
make format   # organiser les imports et appliquer Black
make check    # Ruff, Black --check, tests et cohérence du verrou Poetry
```

Les outils sont dans un groupe optionnel : `poetry install --only main` prépare
uniquement l’exécution. Aucun outil de formatage n’est requis au runtime.

Les tests couvrent les splits, les références temporelles, l’absence de fuite
vers le test, les ajustements des modèles locaux, les erreurs de configuration,
la portabilité des chemins et les interactions de l’interface. Les tests unitaires
Chronos utilisent un double contrôlé : ils ne certifient pas le fonctionnement de
son téléchargement externe. Cette validation d’intégration nécessite les poids.


## 8. Observabilité

`tracking/logging.py` centralise Loguru et son adaptateur pour le logging standard.
La configuration est externe et validée ; les points d’entrée créent le journal
et les appels répétés réutilisent ses sorties. Une file d’écriture évite que les
messages des threads Streamlit s’entremêlent. La rotation et la rétention limitent
la croissance du journal ; les archives sont compressées et ignorées par Git.

Chaque appel à `run_experiment` crée un contexte Loguru identifié par `run_id`.
Les lignes de journal indiquent l’heure locale avec décalage UTC, le niveau,
l’identifiant d’expérience, le module et la fonction. Les erreurs de modèle sont
consignées avec leur trace avant de laisser continuer les autres modèles.
Les exceptions inattendues sont journalisées puis propagées : le logger ne les
transforme pas silencieusement en résultats valides.

Les tests vérifient l’écriture UTF-8, le relais du logging standard, les traces
d’exception, l’identifiant de contexte, l’absence de doublons et la rotation avec
compression. Les fichiers de résultats restent distincts du journal d’exécution.
