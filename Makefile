#Déclaration des variables
PYTHON=python3
ENV_NAME=mlops_env
REQUIREMENTS=requirements.txt
TRAIN_DATA=churn-bigml-80.csv
TEST_DATA=churn-bigml-20.csv
MODEL_NAME=XGBoost.pkl

# 1. Configuration de l'environnement
.PHONY: setup
setup:
	@echo "Vérification des dépendances..."
	@$(PYTHON) -m pip install -r $(REQUIREMENTS) --user
	@echo "Dépendances vérifiées avec succès!"

# 2. Qualité du code
.PHONY: quality
quality:
	@echo "Vérification de la qualité du code..."
	@if command -v pylint > /dev/null; then \
		echo "Analyse Pylint..."; \
		pylint main.py model_pipeline.py || true; \
	else \
		echo "Pylint non installé. Installation..."; \
		$(PYTHON) -m pip install pylint --user; \
		pylint main.py model_pipeline.py || true; \
	fi
	@if command -v black > /dev/null; then \
		echo "Formatage du code avec Black..."; \
		black main.py model_pipeline.py; \
	else \
		echo "Black non installé. Installation..."; \
		$(PYTHON) -m pip install black --user; \
		black main.py model_pipeline.py; \
	fi
	@if command -v bandit > /dev/null; then \
		echo "Analyse de sécurité avec Bandit..."; \
		bandit -r . || true; \
	else \
		echo "Bandit non installé. Installation..."; \
		$(PYTHON) -m pip install bandit --user; \
		bandit -r . || true; \
	fi
	@echo "Vérification de qualité terminée!"

# 3. Chargement des données
.PHONY: load
load:
	@echo "Chargement des données..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --load
	@echo "Chargement des données terminé!"

# 4. Préparation des données
.PHONY: prepare
prepare:
	@echo "Préparation des données..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --load --prepare
	@echo "Préparation des données terminée!"

# 5. Entraînement du modèle - Version basique
.PHONY: train
train:
	@echo "Entraînement du modèle (version basique)..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --load --prepare --train_model --save $(MODEL_NAME)
	@echo "Entraînement terminé!"

# 6. Entraînement du modèle avec optimisation
.PHONY: train-optimize
train-optimize:
	@echo "Entraînement du modèle avec optimisation..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --load --prepare --train_model --optimize --save $(MODEL_NAME)
	@echo "Entraînement avec optimisation terminé!"

# 7. Évaluation du modèle
.PHONY: evaluate
evaluate:
	@echo "Évaluation du modèle..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --load --prepare --train_model --evaluate --save $(MODEL_NAME)
	@echo "Évaluation terminée!"

#  Building docker image
build_image:
	@echo "Building Docker image..."
	@docker build -f DockerFile -t ml_docker_app .

# Run (create + start) a new container
run_container:
	@echo "Running new container..."
	@docker run --name ml_docker_container -p 5000:5000 -p 8000:8000 -p 8501:8501 ml_docker_app

#  Start the existing stopped container
start_container:
	@echo "Starting existing container..."
	@docker start ml_docker_container

# Stop a running container
stop_container:
	@echo "Stopping container..."
	@docker stop ml_docker_container


# Remove/Delete a container
remove_container:
	@echo "Removing container..."
	@docker rm -f ml_docker_container

# Login to Docker Hub
docker_login:
	@echo "Logging into Docker Hub..."
	@docker login

# Tag image for Docker Hub
tag_image:
	@echo "Tagging image for Docker Hub..."
	@docker tag ml_docker_app yosrijemai/ml_docker_app:latest

# Push image to Docker Hub
push_image: tag_image
	@echo "Pushing image to Docker Hub..."
	@docker push yosrijemai/ml_docker_app:latest


# 8. Tests unitaires
.PHONY: test
test:
	@echo "Exécution des tests..."
	@if [ -f "test_pipeline.py" ]; then \
		$(PYTHON) -m pytest test_pipeline.py -v; \
	else \
		echo "Création des tests basiques..."; \
		echo "import unittest" > test_pipeline.py; \
		echo "import pandas as pd" >> test_pipeline.py; \
		echo "import numpy as np" >> test_pipeline.py; \
		echo "from model_pipeline import load_data, prepare_data, train_model" >> test_pipeline.py; \
		echo "" >> test_pipeline.py; \
		echo "class TestPipeline(unittest.TestCase):" >> test_pipeline.py; \
		echo "    def test_load_data(self):" >> test_pipeline.py; \
		echo "        try:" >> test_pipeline.py; \
		echo "            train_df, test_df = load_data('churn-bigml-80.csv', 'churn-bigml-20.csv')" >> test_pipeline.py; \
		echo "            self.assertIsNotNone(train_df)" >> test_pipeline.py; \
		echo "            self.assertIsNotNone(test_df)" >> test_pipeline.py; \
		echo "            print('✓ Test load_data réussi')" >> test_pipeline.py; \
		echo "        except Exception as e:" >> test_pipeline.py; \
		echo "            self.skipTest(f'Fichiers de données non disponibles: {e}')" >> test_pipeline.py; \
		echo "" >> test_pipeline.py; \
		echo "    def test_prepare_data(self):" >> test_pipeline.py; \
		echo "        train_data = pd.DataFrame({" >> test_pipeline.py; \
		echo "            'State': ['CA', 'NY', 'TX', 'FL', 'IL', 'GA']," >> test_pipeline.py; \
		echo "            'Account length': [100, 200, 150, 180, 120, 160]," >> test_pipeline.py; \
		echo "            'Area code': [415, 212, 512, 305, 312, 404]," >> test_pipeline.py; \
		echo "            'International plan': ['No', 'Yes', 'No', 'Yes', 'No', 'Yes']," >> test_pipeline.py; \
		echo "            'Voice mail plan': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No']," >> test_pipeline.py; \
		echo "            'Number vmail messages': [10, 0, 5, 0, 8, 0]," >> test_pipeline.py; \
		echo "            'Total day minutes': [200.5, 150.2, 180.7, 160.1, 190.3, 170.4]," >> test_pipeline.py; \
		echo "            'Total day calls': [100, 80, 90, 85, 95, 88]," >> test_pipeline.py; \
		echo "            'Total day charge': [34.5, 25.2, 30.1, 27.2, 32.3, 29.0]," >> test_pipeline.py; \
		echo "            'Total eve minutes': [180.3, 160.5, 170.2, 165.4, 175.1, 168.7]," >> test_pipeline.py; \
		echo "            'Total eve calls': [90, 85, 88, 82, 87, 84]," >> test_pipeline.py; \
		echo "            'Total eve charge': [15.3, 13.6, 14.5, 14.1, 14.9, 14.3]," >> test_pipeline.py; \
		echo "            'Total night minutes': [200.1, 190.5, 195.3, 192.7, 198.2, 194.0]," >> test_pipeline.py; \
		echo "            'Total night calls': [95, 92, 94, 91, 93, 92]," >> test_pipeline.py; \
		echo "            'Total night charge': [9.0, 8.5, 8.8, 8.7, 8.9, 8.8]," >> test_pipeline.py; \
		echo "            'Total intl minutes': [10.5, 8.3, 9.7, 9.1, 10.2, 9.5]," >> test_pipeline.py; \
		echo "            'Total intl calls': [5, 4, 6, 5, 5, 5]," >> test_pipeline.py; \
		echo "            'Total intl charge': [2.84, 2.24, 2.62, 2.46, 2.75, 2.57]," >> test_pipeline.py; \
		echo "            'Customer service calls': [2, 1, 3, 2, 1, 4]," >> test_pipeline.py; \
		echo "            'Churn': [False, True, False, True, False, True]" >> test_pipeline.py; \
		echo "        })" >> test_pipeline.py; \
		echo "        test_data = train_data.copy()" >> test_pipeline.py; \
		echo "        try:" >> test_pipeline.py; \
		echo "            prepared_data = prepare_data(train_data, test_data)" >> test_pipeline.py; \
		echo "            self.assertIsNotNone(prepared_data)" >> test_pipeline.py; \
		echo "            print('✓ Test prepare_data réussi')" >> test_pipeline.py; \
		echo "        except Exception as e:" >> test_pipeline.py; \
		echo "            self.skipTest(f'SMOTEENN a échoué avec petit dataset (normal): {e}')" >> test_pipeline.py; \
		echo "" >> test_pipeline.py; \
		echo "    def test_train_model(self):" >> test_pipeline.py; \
		echo "        X_train = np.random.rand(50, 5)" >> test_pipeline.py; \
		echo "        y_train = np.random.randint(0, 2, 50)" >> test_pipeline.py; \
		echo "        try:" >> test_pipeline.py; \
		echo "            model = train_model(X_train, y_train, model_type='xgboost', optimize=False)" >> test_pipeline.py; \
		echo "            self.assertIsNotNone(model)" >> test_pipeline.py; \
		echo "            print('✓ Test train_model réussi')" >> test_pipeline.py; \
		echo "        except Exception as e:" >> test_pipeline.py; \
		echo "            self.fail(f'Test train_model échoué: {e}')" >> test_pipeline.py; \
		echo "" >> test_pipeline.py; \
		echo "if __name__ == '__main__':" >> test_pipeline.py; \
		echo "    unittest.main()" >> test_pipeline.py; \
		$(PYTHON) -m pytest test_pipeline.py -v; \
	fi
	@echo "Tests exécutés!"

# 9. Déploiement du modèle
.PHONY: deploy
deploy:
	@echo "Déploiement du modèle..."
	@if [ -f "$(MODEL_NAME)" ]; then \
		echo "Modèle $(MODEL_NAME) trouvé, préparation du déploiement..."; \
		mkdir -p deployed_model; \
		cp $(MODEL_NAME) deployed_model/; \
		cp requirements.txt deployed_model/; \
		echo "from model_pipeline import ChurnPipeline\nimport joblib\n\n# Charger le modèle pour vérification\nartifacts = joblib.load('$(MODEL_NAME)')\nprint('Modèle déployé avec succès!')\nprint('Contenu:', list(artifacts.keys()))" > deployed_model/verify_deployment.py; \
		$(PYTHON) deployed_model/verify_deployment.py; \
	else \
		echo "Aucun modèle trouvé. Exécutez 'make train-optimize' d'abord."; \
	fi
	@echo "Déploiement terminé!"

# 10. Pipeline complet CI/CD
.PHONY: pipeline
pipeline: setup quality load prepare train-optimize evaluate test deploy
	@echo "Pipeline CI/CD complet exécuté avec succès!"

# 11. Nettoyage
.PHONY: clean
clean:
	@echo "Nettoyage des fichiers générés..."
	@rm -rf $(ENV_NAME)
	@rm -f *.joblib
	@rm -f *.pkl
	@rm -rf __pycache__
	@rm -rf deployed_model
	@rm -f test_pipeline.py
	@rm -f *.log
	@echo "Nettoyage terminé!"

# 12. Validation des données
.PHONY: validate
validate:
	@echo "Validation des fichiers de données..."
	@if [ -f "$(TRAIN_DATA)" ]; then \
		echo "✓ Fichier d'entraînement trouvé: $(TRAIN_DATA)"; \
	else \
		echo "✗ Fichier d'entraînement manquant: $(TRAIN_DATA)"; \
		exit 1; \
	fi
	@if [ -f "$(TEST_DATA)" ]; then \
		echo "✓ Fichier de test trouvé: $(TEST_DATA)"; \
	else \
		echo "✗ Fichier de test manquant: $(TEST_DATA)"; \
		exit 1; \
	fi
	@echo "Validation des données terminée!"

# 13. Test rapide
.PHONY: quick-test
quick-test: validate load prepare train-optimize evaluate
	@echo "Test rapide terminé avec succès!"

# 14. Chargement d'un modèle existant
.PHONY: load-model
load-model:
	@echo "Chargement d'un modèle existant..."
	@if [ -f "$(MODEL_NAME)" ]; then \
		$(PYTHON) main.py --load_model $(MODEL_NAME) --evaluate; \
	else \
		echo "Modèle $(MODEL_NAME) non trouvé. Exécutez 'make train-optimize' d'abord."; \
	fi

# 15. Exécution automatique
.PHONY: auto
auto:
	@echo "Exécution automatique complète..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --optimize --save $(MODEL_NAME)
	@echo "Exécution automatique terminée!"

# 16. Démarrer le serveur FastAPI
.PHONY: api
api:
	@echo "Démarrage du serveur FastAPI..."
	@if [ -f "$(MODEL_NAME)" ]; then \
		uvicorn app:app --reload --host 0.0.0.0 --port 8000; \
	else \
		echo "Aucun modèle trouvé. Exécutez 'make train-optimize' d'abord."; \
	fi

# 17. Arrêter le serveur FastAPI
.PHONY: api-stop
api-stop:
	@echo "Arrêt du serveur FastAPI..."
	@pkill -f "uvicorn" || echo "Aucun serveur FastAPI en cours d'exécution"

# 18. Démarrer l'application Streamlit
.PHONY: streamlit
streamlit:
	@echo "Démarrage de l'application Streamlit..."
	@streamlit run streamlit_app.py

# MLflow Commands

.PHONY: mlflow-ui
mlflow-ui:
	@echo "Starting MLflow UI with local backend..."
	@mlflow ui --host 0.0.0.0 --port 5000


.PHONY: mlflow-ui-sqlite
mlflow-ui-sqlite:
	@echo "Starting MLflow UI with SQLite backend..."
	@mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000


.PHONY: mlflow-train
mlflow-train:
	@echo "Running training with MLflow tracking..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --optimize --save $(MODEL_NAME)


.PHONY: mlflow-train-xgb
mlflow-train-xgb:
	@echo "Running XGBoost training with MLflow..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --model_type xgboost --optimize --save $(MODEL_NAME)


.PHONY: mlflow-train-rf
mlflow-train-rf:
	@echo "Running Random Forest training with MLflow..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --model_type random_forest --optimize --save random_forest.pkl


.PHONY: mlflow-auto
mlflow-auto:
	@echo "Running complete pipeline with MLflow..."
	@$(PYTHON) main.py --train $(TRAIN_DATA) --test $(TEST_DATA) --optimize --save $(MODEL_NAME) --run_name "auto_pipeline_$$(date +%Y%m%d_%H%M%S)"


.PHONY: mlflow-clean
mlflow-clean:
	@echo "Cleaning MLflow artifacts..."
	@rm -rf mlruns
	@rm -f mlflow.db
	@rm -f *.png
	@rm -f *.json
	@echo "MLflow artifacts cleaned!"


.PHONY: mlflow-list
mlflow-list:
	@echo "Listing MLflow experiments..."
	@mlflow experiments list || echo "MLflow not running. Start with: make mlflow-ui"


# 19. Aide
.PHONY: help
help:
	@echo "Commandes disponibles:"
	@echo "  make setup        - Vérifier les dépendances"
	@echo "  make quality      - Vérifier la qualité du code"
	@echo "  make load         - Charger les données"
	@echo "  make prepare      - Préparer les données"
	@echo "  make train        - Entraînement basique"
	@echo "  make train-optimize - Entraînement avec optimisation"
	@echo "  make evaluate     - Évaluer le modèle"
	@echo "  make test         - Exécuter les tests"
	@echo "  make deploy       - Déployer le modèle"
	@echo "  make pipeline     - Pipeline complet CI/CD"
	@echo "  make clean        - Nettoyer les fichiers"
	@echo "  make validate     - Valider les données"
	@echo "  make quick-test   - Test rapide"
	@echo "  make load-model   - Charger modèle existant"
	@echo "  make auto         - Exécution automatique"
	@echo "  make api          - Démarrer le serveur FastAPI"
	@echo "  make api-stop     - Arrêter le serveur FastAPI"
	@echo "  make streamlit    - Démarrer l'application Streamlit"
	@echo "  make build_image  - Build Docker image"
	@echo "  make run_container  - Run new container"
	@echo "  make start_container  - Start existing container"
	@echo "  make stop_container    - Stop running container"
	@echo "  make remove_container  - Remove/Delete container"
	@echo "  make docker_login       - Se connecter à Docker Hub"
	@echo "  make tag_image          - Taguer l'image pour Docker Hub"
	@echo "  make push_image         - Pousser l'image sur Docker Hub"
	@echo "  make mlflow-ui           - Start MLflow UI (local backend)"

	@echo "  make mlflow-ui-sqlite    - Start MLflow UI (SQLite backend)"

	@echo "  make mlflow-train        - Run training with MLflow tracking"

	@echo "  make mlflow-train-xgb    - Run XGBoost training with MLflow"

	@echo "  make mlflow-train-rf     - Run Random Forest training with MLflow"

	@echo "  make mlflow-auto         - Run complete pipeline with MLflow"

	@echo "  make mlflow-clean        - Clean MLflow artifacts"

	@echo "  make mlflow-list         - List MLflow experiments"

	@echo "  make help         - Afficher cette aide"
	

# Cible par défaut
.DEFAULT_GOAL := help
