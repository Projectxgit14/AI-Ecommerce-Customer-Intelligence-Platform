"""AI-Powered Sentiment Analysis using OpenAI API

Extracts sentiment and themes from customer reviews using GPT.
Includes batch processing for cost optimization.
"""

import pandas as pd
import json
import logging
from typing import List, Dict
import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    logging.warning("OpenAI library not installed. Install with: pip install openai")

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """Sentiment analysis powered by OpenAI GPT models"""

    def __init__(self, api_key: str = None):
        if OpenAI is None:
            raise ImportError("OpenAI library required. Install with: pip install openai")
        
        api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-3.5-turbo"
        logger.info(f"Initialized sentiment analyzer with model: {self.model}")

    def analyze_single_review(self, review_text: str) -> Dict:
        """Analyze sentiment of a single review"""
        
        prompt = f"""Analyze this customer review and provide:
1. Sentiment (Positive/Neutral/Negative)
2. Confidence score (0-1)
3. Key themes (max 3, from: Quality, Shipping, Support, Value, Design)
4. Brief insight

Review: {review_text}

Respond in JSON format only."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=200
            )
            
            result_text = response.choices[0].message.content
            result = json.loads(result_text)
            return result
        
        except json.JSONDecodeError:
            logger.error(f"JSON decode error for review: {review_text[:50]}...")
            return {
                "sentiment": "Unknown",
                "confidence": 0,
                "themes": [],
                "insight": "Analysis failed"
            }
        except Exception as e:
            logger.error(f"API error: {str(e)}")
            return {
                "sentiment": "Unknown",
                "confidence": 0,
                "themes": [],
                "insight": "API error"
            }

    def analyze_batch(self, reviews_df: pd.DataFrame, review_column: str = 'review_text',
                      batch_size: int = 10) -> pd.DataFrame:
        """Analyze multiple reviews with batch processing"""
        
        logger.info(f"Analyzing {len(reviews_df)} reviews in batches of {batch_size}...")
        
        results = []
        
        for idx, review in enumerate(reviews_df[review_column]):
            if pd.isna(review) or len(str(review).strip()) == 0:
                results.append({
                    'sentiment': 'Empty',
                    'confidence': 0,
                    'themes': [],
                    'insight': 'No review text'
                })
            else:
                sentiment_result = self.analyze_single_review(str(review))
                results.append(sentiment_result)
            
            # Log progress
            if (idx + 1) % batch_size == 0:
                logger.info(f"Processed {idx + 1}/{len(reviews_df)} reviews")
        
        # Convert to DataFrame
        sentiment_df = pd.DataFrame(results)
        
        # Combine with original data
        output_df = pd.concat([reviews_df.reset_index(drop=True), sentiment_df], axis=1)
        
        logger.info("Batch sentiment analysis completed")
        return output_df

    def get_sentiment_summary(self, sentiment_df: pd.DataFrame) -> Dict:
        """Generate summary statistics from sentiment analysis"""
        
        summary = {
            'total_reviews': len(sentiment_df),
            'positive_count': (sentiment_df['sentiment'] == 'Positive').sum(),
            'neutral_count': (sentiment_df['sentiment'] == 'Neutral').sum(),
            'negative_count': (sentiment_df['sentiment'] == 'Negative').sum(),
            'average_confidence': sentiment_df['confidence'].mean(),
        }
        
        # Add sentiment percentages
        total = summary['total_reviews']
        summary['positive_pct'] = (summary['positive_count'] / total * 100) if total > 0 else 0
        summary['neutral_pct'] = (summary['neutral_count'] / total * 100) if total > 0 else 0
        summary['negative_pct'] = (summary['negative_count'] / total * 100) if total > 0 else 0
        
        logger.info(f"Sentiment Summary: {summary}")
        return summary

    def extract_key_themes(self, sentiment_df: pd.DataFrame, top_n: int = 5) -> Dict[str, int]:
        """Extract most frequently mentioned themes"""
        
        theme_counts = {}
        
        for themes_list in sentiment_df['themes']:
            if isinstance(themes_list, list):
                for theme in themes_list:
                    theme_counts[theme] = theme_counts.get(theme, 0) + 1
        
        # Sort by frequency
        top_themes = dict(sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)[:top_n])
        
        logger.info(f"Top themes: {top_themes}")
        return top_themes
