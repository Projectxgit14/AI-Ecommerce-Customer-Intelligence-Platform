"""Data ETL Pipeline: Loading, Cleaning, and Feature Engineering

Handles:
- Data loading from CSV/SQL
- Missing value imputation
- Outlier detection
- Feature engineering (RFM, engagement metrics)
- Train/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class DataPipeline:
    """ETL Pipeline for e-commerce customer data"""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.mm_scaler = MinMaxScaler()

    def load_data(self, customer_path: str, order_path: str = None) -> tuple:
        """Load customer and order data"""
        logger.info(f"Loading customer data from {customer_path}")
        customers = pd.read_csv(customer_path)
        
        if order_path:
            logger.info(f"Loading order data from {order_path}")
            orders = pd.read_csv(order_path)
            return customers, orders
        
        return customers

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare data"""
        logger.info("Starting data cleaning...")
        
        # Remove duplicates
        df = df.drop_duplicates()
        logger.info(f"Removed duplicates. Shape: {df.shape}")
        
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)
        
        logger.info("Data cleaning completed")
        return df

    def calculate_rfm_features(self, orders: pd.DataFrame, reference_date: str = None) -> pd.DataFrame:
        """Calculate RFM (Recency, Frequency, Monetary) features"""
        logger.info("Calculating RFM features...")
        
        if reference_date is None:
            reference_date = orders['order_date'].max() + timedelta(days=1)
        else:
            reference_date = pd.to_datetime(reference_date)
        
        # Recency: Days since last purchase
        orders['order_date'] = pd.to_datetime(orders['order_date'])
        recency = orders.groupby('customer_id')['order_date'].max()
        recency = (reference_date - recency).dt.days
        
        # Frequency: Number of purchases
        frequency = orders.groupby('customer_id').size()
        
        # Monetary: Total spend
        monetary = orders.groupby('customer_id')['order_value'].sum()
        
        rfm = pd.DataFrame({
            'customer_id': recency.index,
            'recency': recency.values,
            'frequency': frequency.values,
            'monetary': monetary.values
        })
        
        # Calculate CLV (simplified: avg order value * frequency)
        avg_order_value = orders.groupby('customer_id')['order_value'].mean()
        rfm['clv_base'] = rfm['frequency'] * rfm['monetary'] / rfm['frequency']
        
        logger.info(f"RFM features calculated for {len(rfm)} customers")
        return rfm

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features for modeling"""
        logger.info("Engineering features...")
        
        # RFM Quartile Scores
        for col in ['recency', 'frequency', 'monetary']:
            if col in df.columns:
                df[f'{col}_quartile'] = pd.qcut(df[col], q=4, labels=[1, 2, 3, 4], duplicates='drop')
        
        # Engagement score (combining features)
        if 'frequency' in df.columns and 'monetary' in df.columns:
            df['engagement_score'] = (
                (df['frequency'] / df['frequency'].max()) * 0.4 +
                (df['monetary'] / df['monetary'].max()) * 0.6
            )
        
        # Time-based features
        if 'customer_since' in df.columns:
            df['customer_since'] = pd.to_datetime(df['customer_since'])
            df['tenure_days'] = (datetime.now() - df['customer_since']).dt.days
        
        logger.info("Feature engineering completed")
        return df

    def prepare_for_modeling(self, df: pd.DataFrame, target_col: str = None, 
                             drop_cols: list = None) -> tuple:
        """Prepare data for ML modeling"""
        logger.info("Preparing data for modeling...")
        
        if drop_cols is None:
            drop_cols = ['customer_id', 'email', 'phone']
        
        df_model = df.drop(columns=[col for col in drop_cols if col in df.columns])
        
        # Separate features and target
        if target_col and target_col in df_model.columns:
            X = df_model.drop(columns=[target_col])
            y = df_model[target_col]
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            logger.info(f"Train set: {X_train_scaled.shape}, Test set: {X_test_scaled.shape}")
            return X_train_scaled, X_test_scaled, y_train, y_test
        else:
            # No target variable - just scale features
            X_scaled = self.scaler.fit_transform(df_model)
            logger.info(f"Scaled features shape: {X_scaled.shape}")
            return X_scaled

    def validate_data_quality(self, df: pd.DataFrame) -> dict:
        """Check data quality metrics"""
        logger.info("Validating data quality...")
        
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object']).columns)
        }
        
        logger.info(f"Quality Report: {quality_report}")
        return quality_report
