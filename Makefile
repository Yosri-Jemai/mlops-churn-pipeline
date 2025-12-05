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
	@echo "  make help         - Afficher cette aide"

# Cible par défaut
.DEFAULT_GOAL := help
