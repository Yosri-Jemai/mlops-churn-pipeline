# main.py

import argparse

import os

import sys

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    parser = argparse.ArgumentParser(description="Pipeline de prédiction de churn")

    # Arguments pour les chemins de fichiers

    parser.add_argument(
        "--train", type=str, help="Chemin vers le fichier d'entraînement"
    )

    parser.add_argument("--test", type=str, help="Chemin vers le fichier de test")

    # Arguments pour les étapes séparées

    parser.add_argument(
        "--load", action="store_true", help="Charger uniquement les données"
    )

    parser.add_argument("--prepare", action="store_true", help="Préparer les données")

    parser.add_argument(
        "--train_model", action="store_true", help="Entraîner le modèle"
    )

    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle")

    parser.add_argument(
        "--save", type=str, default="XGBoost.pkl", help="Nom du fichier de sauvegarde"
    )

    parser.add_argument("--load_model", type=str, help="Charger un modèle existant")

    parser.add_argument(
        "--optimize", action="store_true", help="Optimiser les hyperparamètres"
    )

    args = parser.parse_args()

    # Variables pour stocker les données entre les étapes

    prepared_data = None

    trained_model = None

    # Étape 1: Chargement du modèle existant

    if args.load_model:

        print("=" * 60)

        print("CHARGEMENT DU MODÈLE EXISTANT")

        print("=" * 60)

        try:

            model, scaler, encoder_state, encoder_area = load_model(
                args.load_model, "scaler.pkl", "encoder_state.pkl", "encoder_area.pkl"
            )

            print(f"Modèle chargé depuis: {args.load_model}")

            # Pour l'évaluation, nous avons besoin de données de test

            if args.evaluate and args.train and args.test:

                print("Chargement des données pour l'évaluation...")

                train_df, test_df = load_data(args.train, args.test)

                prepared_data = prepare_data(train_df, test_df)

                print("\n" + "=" * 50)

                print("ÉVALUATION DU MODÈLE CHARGÉ")

                print("=" * 50)

                evaluate_model(
                    model,
                    prepared_data["X_test_scaled"],
                    prepared_data["y_test"],
                    "Modèle chargé",
                )

            return

        except Exception as e:

            print(f"Erreur lors du chargement du modèle: {e}")

            return

    # Étape 2: Chargement des données

    if args.load:

        print("=" * 60)

        print("CHARGEMENT DES DONNÉES")

        print("=" * 60)

        if not args.train or not args.test:

            print("ERREUR: --train et --test sont requis pour --load")

            return

        if not os.path.exists(args.train):

            print(f"ERREUR: Fichier d'entraînement introuvable: {args.train}")

            return

        if not os.path.exists(args.test):

            print(f"ERREUR: Fichier de test introuvable: {args.test}")

            return

        train_df, test_df = load_data(args.train, args.test)

        print("Données chargées avec succès!")

    # Étape 3: Préparation des données

    if args.prepare:

        print("=" * 60)

        print("PRÉPARATION DES DONNÉES")

        print("=" * 60)

        try:

            if "train_df" not in locals() or "test_df" not in locals():

                train_df, test_df = load_data(args.train, args.test)

            prepared_data = prepare_data(train_df, test_df)

            print("Données préparées avec succès!")

        except Exception as e:

            print(f"Erreur lors de la préparation: {e}")

            return

    # Étape 4: Entraînement du modèle

    if args.train_model:

        print("=" * 60)

        print("ENTRAÎNEMENT DU MODÈLE")

        print("=" * 60)

        if prepared_data is None:

            print(
                "ERREUR: Les données doivent être préparées d'abord (utilisez --prepare)"
            )

            return

        trained_model = train_model(
            prepared_data["X_train_scaled"],
            prepared_data["y_train"],
            model_type="xgboost",
            optimize=args.optimize,
        )

        print("Modèle entraîné avec succès!")

    # Étape 5: Évaluation du modèle

    if args.evaluate:

        print("=" * 60)

        print("ÉVALUATION DU MODÈLE")

        print("=" * 60)

        if trained_model is None:

            print("ERREUR: Aucun modèle disponible pour l'évaluation")

            return

        if prepared_data is None:

            print(
                "ERREUR: Les données de test doivent être préparées d'abord (utilisez --prepare)"
            )

            return

        print("\n" + "=" * 50)

        print("ÉVALUATION XGBOOST")

        print("=" * 50)

        evaluate_model(
            trained_model,
            prepared_data["X_test_scaled"],
            prepared_data["y_test"],
            "XGBoost",
        )

    # Étape 6: Sauvegarde du modèle

    if args.save and trained_model is not None and prepared_data is not None:

        print("=" * 60)

        print("SAUVEGARDE DU MODÈLE")

        print("=" * 60)

        save_model(
            model=trained_model,
            scaler=prepared_data["scaler"],
            encoder_state=prepared_data["encoder_state"],
            encoder_area=prepared_data["encoder_area"],
            model_path=args.save,
            scaler_path="scaler.pkl",
            encoder_state_path="encoder_state.pkl",
            encoder_area_path="encoder_area.pkl",
        )

    # Mode automatique: exécution complète si aucun argument d'étape n'est spécifié

    if not any(
        [args.load, args.prepare, args.train_model, args.evaluate, args.load_model]
    ):

        print("=" * 60)

        print("EXÉCUTION AUTOMATIQUE COMPLÈTE")

        print("=" * 60)

        if not args.train or not args.test:

            print("ERREUR: --train et --test sont requis pour l'exécution automatique")

            return

        # Chargement des données

        train_df, test_df = load_data(args.train, args.test)

        # Préparation des données

        prepared_data = prepare_data(train_df, test_df)

        # Entraînement

        trained_model = train_model(
            prepared_data["X_train_scaled"],
            prepared_data["y_train"],
            model_type="xgboost",
            optimize=args.optimize,
        )

        # Évaluation

        print("\n" + "=" * 50)

        print("ÉVALUATION XGBOOST")

        print("=" * 50)

        evaluate_model(
            trained_model,
            prepared_data["X_test_scaled"],
            prepared_data["y_test"],
            "XGBoost",
        )

        # Sauvegarde

        save_model(
            model=trained_model,
            scaler=prepared_data["scaler"],
            encoder_state=prepared_data["encoder_state"],
            encoder_area=prepared_data["encoder_area"],
            model_path=args.save,
            scaler_path="scaler.pkl",
            encoder_state_path="encoder_state.pkl",
            encoder_area_path="encoder_area.pkl",
        )


if __name__ == "__main__":

    main()
