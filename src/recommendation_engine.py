"""Collaborative Filtering Recommendation Engine

Implements:
- User-based collaborative filtering
- Matrix factorization
- Cold-start handling
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import logging

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Personalized product recommendation using collaborative filtering"""

    def __init__(self, min_common_items=2):
        self.min_common_items = min_common_items
        self.user_item_matrix = None
        self.similarity_matrix = None
        self.product_catalog = None

    def build_user_item_matrix(self, orders_df: pd.DataFrame):
        """Build user-item interaction matrix from order history"""
        logger.info("Building user-item interaction matrix...")
        
        # Create pivot table (customers x products) with ratings/frequencies
        self.user_item_matrix = orders_df.pivot_table(
            index='customer_id',
            columns='product_id',
            values='order_count',  # or rating
            fill_value=0
        )
        
        # Normalize to 0-1 scale
        self.user_item_matrix = self.user_item_matrix / self.user_item_matrix.max().max()
        
        logger.info(f"Matrix shape: {self.user_item_matrix.shape}")

    def compute_user_similarity(self):
        """Calculate cosine similarity between users"""
        logger.info("Computing user similarity matrix...")
        
        # Cosine similarity between user preference vectors
        self.similarity_matrix = cosine_similarity(self.user_item_matrix)
        self.similarity_matrix = pd.DataFrame(
            self.similarity_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        
        logger.info("User similarity computed")

    def get_recommendations(self, customer_id: int, n_recommendations: int = 5) -> list:
        """Get top N product recommendations for a customer"""
        
        if self.similarity_matrix is None:
            raise ValueError("Call compute_user_similarity() first")
        
        if customer_id not in self.similarity_matrix.index:
            logger.warning(f"Customer {customer_id} not in dataset (cold start)")
            return self._get_popular_products(n_recommendations)
        
        # Find similar users
        similar_users = self.similarity_matrix[customer_id].sort_values(ascending=False)[1:11]
        
        # Get products liked by similar users but not by target customer
        customer_purchases = self.user_item_matrix.loc[customer_id]
        customer_purchases = customer_purchases[customer_purchases > 0].index
        
        recommendations = {}
        
        for similar_user_id, similarity in similar_users.items():
            similar_user_purchases = self.user_item_matrix.loc[similar_user_id]
            similar_user_purchases = similar_user_purchases[similar_user_purchases > 0].index
            
            # Products liked by similar user but not purchased by target customer
            new_products = set(similar_user_purchases) - set(customer_purchases)
            
            for product_id in new_products:
                if product_id not in recommendations:
                    recommendations[product_id] = 0
                # Weight score by user similarity and product rating
                recommendations[product_id] += similarity * self.user_item_matrix.loc[similar_user_id, product_id]
        
        # Sort by score and return top N
        top_products = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        return [product[0] for product in top_products]

    def _get_popular_products(self, n_recommendations: int) -> list:
        """Fallback: recommend most popular products (for new customers)"""
        logger.info("Using popular products for cold start")
        popularity = self.user_item_matrix.mean(axis=0).sort_values(ascending=False)
        return popularity.head(n_recommendations).index.tolist()

    def batch_recommend(self, customer_ids: list, n_recommendations: int = 5) -> pd.DataFrame:
        """Generate recommendations for multiple customers"""
        logger.info(f"Generating recommendations for {len(customer_ids)} customers...")
        
        recommendations_list = []
        
        for cust_id in customer_ids:
            recs = self.get_recommendations(cust_id, n_recommendations)
            recommendations_list.append({
                'customer_id': cust_id,
                'recommendations': ','.join(map(str, recs))
            })
        
        recommendations_df = pd.DataFrame(recommendations_list)
        logger.info(f"Generated {len(recommendations_df)} recommendation sets")
        
        return recommendations_df
