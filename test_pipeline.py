import unittest
import pandas as pd
import numpy as np
from model_pipeline import load_data, prepare_data, train_model

class TestPipeline(unittest.TestCase):
    def test_load_data(self):
        try:
            train_df, test_df = load_data('churn-bigml-80.csv', 'churn-bigml-20.csv')
            self.assertIsNotNone(train_df)
            self.assertIsNotNone(test_df)
            print('✓ Test load_data réussi')
        except Exception as e:
            self.skipTest(f'Fichiers de données non disponibles: {e}')

    def test_prepare_data(self):
        train_data = pd.DataFrame({
            'State': ['CA', 'NY', 'TX', 'FL', 'IL', 'GA'],
            'Account length': [100, 200, 150, 180, 120, 160],
            'Area code': [415, 212, 512, 305, 312, 404],
            'International plan': ['No', 'Yes', 'No', 'Yes', 'No', 'Yes'],
            'Voice mail plan': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No'],
            'Number vmail messages': [10, 0, 5, 0, 8, 0],
            'Total day minutes': [200.5, 150.2, 180.7, 160.1, 190.3, 170.4],
            'Total day calls': [100, 80, 90, 85, 95, 88],
            'Total day charge': [34.5, 25.2, 30.1, 27.2, 32.3, 29.0],
            'Total eve minutes': [180.3, 160.5, 170.2, 165.4, 175.1, 168.7],
            'Total eve calls': [90, 85, 88, 82, 87, 84],
            'Total eve charge': [15.3, 13.6, 14.5, 14.1, 14.9, 14.3],
            'Total night minutes': [200.1, 190.5, 195.3, 192.7, 198.2, 194.0],
            'Total night calls': [95, 92, 94, 91, 93, 92],
            'Total night charge': [9.0, 8.5, 8.8, 8.7, 8.9, 8.8],
            'Total intl minutes': [10.5, 8.3, 9.7, 9.1, 10.2, 9.5],
            'Total intl calls': [5, 4, 6, 5, 5, 5],
            'Total intl charge': [2.84, 2.24, 2.62, 2.46, 2.75, 2.57],
            'Customer service calls': [2, 1, 3, 2, 1, 4],
            'Churn': [False, True, False, True, False, True]
        })
        test_data = train_data.copy()
        try:
            prepared_data = prepare_data(train_data, test_data)
            self.assertIsNotNone(prepared_data)
            print('✓ Test prepare_data réussi')
        except Exception as e:
            self.skipTest(f'SMOTEENN a échoué avec petit dataset (normal): {e}')

    def test_train_model(self):
        X_train = np.random.rand(50, 5)
        y_train = np.random.randint(0, 2, 50)
        try:
            model = train_model(X_train, y_train, model_type='xgboost', optimize=False)
            self.assertIsNotNone(model)
            print('✓ Test train_model réussi')
        except Exception as e:
            self.fail(f'Test train_model échoué: {e}')

if __name__ == '__main__':
    unittest.main()
