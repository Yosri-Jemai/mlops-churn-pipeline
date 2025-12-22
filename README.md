# 🚀 Pipeline MLOps de Prédiction de Churn

Un pipeline MLOps complet pour la prédiction de l'attrition client utilisant le machine learning, conteneurisé avec Docker, et intégrant un monitoring complet avec la stack ELK.

## 📊 Vue d'ensemble du Projet

Ce projet implémente un pipeline MLOps de bout en bout pour prédire l'attrition client. Il inclut le traitement des données, l'entraînement des modèles, un service d'API REST, un tableau de bord web et un monitoring complet.

## 🏗️ Architecture

```mermaid
graph LR
    A[Données] --> B[Pipeline d'Entraînement]
    B --> C[FastAPI]
    B --> E[MLflow]
    E --> F[Elasticsearch]
    F --> G[Kibana]
    B --> D[Streamlit]
    C --> H[API REST]
    G --> J[Monitoring]
    D --> f[Web UI]
```

## ✨ Fonctionnalités

🤖 Pipeline ML : Prétraitement, entraînement et évaluation automatisés

🐳 Conteneurisation : Docker Compose pour un déploiement complet

📈 Intégration MLflow : Suivi d'expériences et registre de modèles

🔍 Stack ELK : Journalisation, monitoring et visualisation

🚀 FastAPI : API REST haute performance pour les prédictions

📊 Streamlit : Tableau de bord web interactif

🔧 Makefile : Interface en ligne de commande simplifiée

✅ Tests Automatisés : Vérifications de qualité et validation



## 📁 Structure du Projet

```
.
├── app.py                 # Application FastAPI
├── main.py                # Pipeline d'entraînement principal
├── model_pipeline.py     # Logique du pipeline ML
├── streamlit_app.py      # Tableau de bord Streamlit
├── docker-compose.yml    # Configuration multi-conteneurs
├── Dockerfile            # Conteneur de l'application
├── Makefile              # Commandes d'automatisation
├── requirements.txt      # Dépendances Python
├── mlflow_config.py      # Configuration MLflow
├── logging_setup.py      # Journalisation Elasticsearch
├── churn-bigml-80.csv    # Données d'entraînement (80%)
├── churn-bigml-20.csv    # Données de test (20%)
├── XGBoost.pkl           # Modèle entraîné
└── *.pkl                 # Artéfacts de prétraitement
```

## 🚀 Démarrage Rapide
#### Prérequis

Docker & Docker Compose
Python 3.8+


##### 1. Cloner & Configurer

```
git clone <url-de-votre-repo>
cd churn-prediction-mlops
```

##### 2. Utiliser Docker Compose


```
docker-compose up -d
```

##### 3. Entraînement complet

```
make mlflow-train
```

## 🌐 Services & Ports


| Service | Port | URL | Objectif |
|---------|------|-----|---------|
| **FastAPI** | 8000 | http://localhost:8000 | API REST |
| **Streamlit** | 8501 | http://localhost:8501 | Tableau de bord |
| **MLflow UI** | 5000 | http://localhost:5000 | Suivi d'expériences |
| **Elasticsearch** | 9200 | http://localhost:9200 | Stockage des logs |

| **Kibana** | 5601 | http://localhost:5601 | Visualisation |
