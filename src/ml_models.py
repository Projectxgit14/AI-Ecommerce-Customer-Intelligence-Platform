"""Machine Learning Models for Churn Prediction and CLV Forecasting

Implements:
- Logistic Regression + Random Forest ensemble for churn prediction
- Gradient Boosting for CLV prediction
- Model evaluation and hyperparameter tuning
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
import pickle
import logging

logger = logging.getLogger(__name__)


class ChurnPredictor:
    """Predicts customer churn probability"""

    def __init__(self):
        self.model = None
        self.feature_importance = None

    def train(self, X_train, y_train, hyperparameter_tuning=False):
        """Train churn prediction model"""
        logger.info("Training churn prediction model...")

        if hyperparameter_tuning:
            # Grid search for optimal hyperparameters
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [5, 10]
            }
            
            rf_model = RandomForestClassifier(random_state=42)
            grid_search = GridSearchCV(rf_model, param_grid, cv=5, n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            logger.info(f"Best parameters: {grid_search.best_params_}")
            self.model = grid_search.best_estimator_
        else:
            # Default Random Forest model
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)

        # Extract feature importance
        self.feature_importance = pd.DataFrame({
            'feature': range(X_train.shape[1]),
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        logger.info("Churn model training completed")

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy': self.model.score(X_test, y_test),
            'auc_roc': roc_auc_score(y_test, y_pred_proba),
            'classification_report': classification_report(y_test, y_pred)
        }

        logger.info(f"Churn Model Evaluation: {metrics['accuracy']:.4f} accuracy, {metrics['auc_roc']:.4f} AUC")
        return metrics

    def predict(self, X):
        """Predict churn probability"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict_proba(X)[:, 1]

    def save_model(self, filepath):
        """Save trained model"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")


class CLVPredictor:
    """Predicts Customer Lifetime Value (12-month forecast)"""

    def __init__(self):
        self.model = None
        self.r2_score = None

    def train(self, X_train, y_train):
        """Train CLV prediction model"""
        logger.info("Training CLV prediction model...")

        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        self.model.fit(X_train, y_train)

        logger.info("CLV model training completed")

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        self.r2_score = r2

        metrics = {
            'mse': mse,
            'rmse': rmse,
            'r2_score': r2,
            'mean_absolute_error': np.mean(np.abs(y_test - y_pred))
        }

        logger.info(f"CLV Model Evaluation: R² = {r2:.4f}, RMSE = ${rmse:.2f}")
        return metrics

    def predict(self, X):
        """Predict CLV"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        predictions = self.model.predict(X)
        return np.maximum(predictions, 0)  # Ensure non-negative CLV

    def save_model(self, filepath):
        """Save trained model"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"CLV model saved to {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        logger.info(f"CLV model loaded from {filepath}")


class ModelEnsemble:
    """Combines churn and CLV predictions for comprehensive scoring"""

    def __init__(self):
        self.churn_model = ChurnPredictor()
        self.clv_model = CLVPredictor()

    def predict_customer_value(self, X):
        """Generate comprehensive customer score"""
        churn_risk = self.churn_model.predict(X)
        clv_forecast = self.clv_model.predict(X)
        
        # Retention value: CLV * (1 - churn_risk)
        retention_value = clv_forecast * (1 - churn_risk)
        
        return pd.DataFrame({
            'churn_risk': churn_risk,
            'clv_forecast': clv_forecast,
            'retention_value': retention_value
        })
