import os
import pickle
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from datetime import datetime

class FraudDetectionModel:
    def __init__(self, model_type='randomforest'):
        """
        Initialize the fraud detection model
        
        Args:
            model_type (str): Type of model to use ('randomforest' or 'xgboost')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.model_version = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.feature_names = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        
        # Try to load existing model
        self._load_model()
        
        # If no model exists, create and train a basic one
        if not self.is_trained:
            self._create_default_model()
    
    def _create_default_model(self):
        """Create a default model with synthetic training data for demonstration"""
        logging.info("Creating default fraud detection model...")
        
        try:
            # Create synthetic training data (in production, use real historical data)
            np.random.seed(42)
            n_samples = 10000
            
            # Generate features
            features = np.random.randn(n_samples, 30)  # 30 features: Time, Amount, V1-V28
            
            # Make Amount and Time more realistic
            features[:, 0] = np.random.exponential(scale=1000, size=n_samples)  # Time
            features[:, 1] = np.random.lognormal(mean=4, sigma=1.5, size=n_samples)  # Amount
            
            # Create labels (fraud is rare, ~0.2% of transactions)
            labels = np.random.choice([0, 1], size=n_samples, p=[0.998, 0.002])
            
            # Make fraud transactions more distinct
            fraud_indices = np.where(labels == 1)[0]
            for idx in fraud_indices:
                # Fraud transactions tend to have higher amounts and unusual V features
                features[idx, 1] *= np.random.uniform(2, 5)  # Higher amounts
                features[idx, 2:] += np.random.normal(0, 2, 28)  # More unusual V features
            
            # Train the model
            self._train_model(features, labels)
            
        except Exception as e:
            logging.error(f"Error creating default model: {e}")
            # Create a very basic model as fallback
            self._create_fallback_model()
    
    def _create_fallback_model(self):
        """Create a basic fallback model"""
        logging.info("Creating fallback fraud detection model...")
        
        if self.model_type == 'randomforest':
            self.model = RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=50,
                max_depth=6,
                random_state=42,
                eval_metric='logloss'
            )
        
        # Fit with minimal dummy data
        dummy_X = np.array([[0] * 30, [1] * 30])
        dummy_y = np.array([0, 1])
        
        self.scaler.fit(dummy_X)
        self.model.fit(self.scaler.transform(dummy_X), dummy_y)
        self.is_trained = True
        
        logging.info("Fallback model created successfully")
    
    def _train_model(self, X, y):
        """Train the fraud detection model"""
        try:
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale the features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Initialize the model
            if self.model_type == 'randomforest':
                self.model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                    class_weight='balanced'
                )
            else:
                self.model = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=8,
                    learning_rate=0.1,
                    random_state=42,
                    eval_metric='logloss',
                    scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1])
                )
            
            # Train the model
            logging.info("Training fraud detection model...")
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate the model
            y_pred = self.model.predict(X_test_scaled)
            y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
            
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'auc': roc_auc_score(y_test, y_pred_proba)
            }
            
            logging.info(f"Model trained successfully. Metrics: {metrics}")
            self.is_trained = True
            
            # Save the model
            self._save_model()
            
            return metrics
            
        except Exception as e:
            logging.error(f"Error training model: {e}")
            self._create_fallback_model()
            return None
    
    def predict_single(self, features):
        """
        Predict fraud probability for a single transaction
        
        Args:
            features (list): List of 30 features [Time, Amount, V1-V28]
            
        Returns:
            dict: Prediction results with probability, classification, and confidence
        """
        try:
            if not self.is_trained:
                return {
                    'probability': 0.0,
                    'is_fraud': False,
                    'confidence': 0.0,
                    'error': 'Model not trained'
                }
            
            # Convert to numpy array and reshape
            features_array = np.array(features).reshape(1, -1)
            
            # Scale features
            features_scaled = self.scaler.transform(features_array)
            
            # Make prediction
            probability = self.model.predict_proba(features_scaled)[0, 1]
            is_fraud = probability > 0.5
            confidence = max(probability, 1 - probability)
            
            return {
                'probability': float(probability),
                'is_fraud': bool(is_fraud),
                'confidence': float(confidence),
                'model_version': self.model_version
            }
            
        except Exception as e:
            logging.error(f"Prediction error: {e}")
            return {
                'probability': 0.0,
                'is_fraud': False,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def predict_batch(self, features_df):
        """
        Predict fraud probability for multiple transactions
        
        Args:
            features_df (pandas.DataFrame): DataFrame with transaction features
            
        Returns:
            pandas.DataFrame: DataFrame with predictions added
        """
        try:
            if not self.is_trained:
                logging.error("Model not trained")
                return features_df
            
            # Ensure all required columns are present
            required_cols = self.feature_names
            missing_cols = [col for col in required_cols if col not in features_df.columns]
            
            if missing_cols:
                logging.warning(f"Missing columns: {missing_cols}. Filling with zeros.")
                for col in missing_cols:
                    features_df[col] = 0.0
            
            # Select and order features
            features_array = features_df[required_cols].values
            
            # Scale features
            features_scaled = self.scaler.transform(features_array)
            
            # Make predictions
            probabilities = self.model.predict_proba(features_scaled)[:, 1]
            predictions = probabilities > 0.5
            
            # Add predictions to dataframe
            result_df = features_df.copy()
            result_df['fraud_probability'] = probabilities
            result_df['is_fraud'] = predictions
            result_df['confidence'] = np.maximum(probabilities, 1 - probabilities)
            result_df['model_version'] = self.model_version
            
            return result_df
            
        except Exception as e:
            logging.error(f"Batch prediction error: {e}")
            return features_df
    
    def _save_model(self):
        """Save the trained model to disk"""
        try:
            model_dir = 'models'
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)
            
            model_path = os.path.join(model_dir, f'{self.model_version}.pkl')
            scaler_path = os.path.join(model_dir, f'{self.model_version}_scaler.pkl')
            
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            logging.info(f"Model saved to {model_path}")
            
        except Exception as e:
            logging.error(f"Error saving model: {e}")
    
    def _load_model(self):
        """Load the most recent trained model from disk"""
        try:
            model_dir = 'models'
            if not os.path.exists(model_dir):
                return False
            
            # Find the most recent model file
            model_files = [f for f in os.listdir(model_dir) if f.endswith('.pkl') and not f.endswith('_scaler.pkl')]
            if not model_files:
                return False
            
            # Get the most recent model
            model_files.sort(reverse=True)
            latest_model = model_files[0]
            model_version = latest_model.replace('.pkl', '')
            
            model_path = os.path.join(model_dir, latest_model)
            scaler_path = os.path.join(model_dir, f'{model_version}_scaler.pkl')
            
            if os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                
                self.model_version = model_version
                self.is_trained = True
                
                logging.info(f"Model loaded from {model_path}")
                return True
            
        except Exception as e:
            logging.error(f"Error loading model: {e}")
        
        return False
    
    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        try:
            if not self.is_trained or self.model is None:
                return {}
            
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
                return dict(zip(self.feature_names, importances))
            else:
                return {}
                
        except Exception as e:
            logging.error(f"Error getting feature importance: {e}")
            return {}
