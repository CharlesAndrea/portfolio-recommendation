"""
Feature selection module for financial time series data.

This module provides functionality to select relevant features based on 
investment horizon buckets (5y, 10y, 15y+) for financial modeling.
"""

import logging
from typing import List, Set, Tuple
import pandas as pd
import sys 

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


class FeatureBucketConfig:
    """Configuration class for feature bucket definitions."""
    
    # Horizon labels: 1260 ≈ 5y, 2520 ≈ 10y, 3780 ≈ 15y was de-scoped
    BUCKETS = {
        "le_5y": {
            "mom": [252, 756, 1260],
            "risk": [252, 756, 1260],
            "beta": [1260],
        },
        "le_10y": {
            "mom": [756, 1260, 2520],
            "risk": [756, 1260, 2520],
            "beta": [2520],
        }
        #"ge_15y": {
        #    "mom": [1260, 2520, 3780],
        #    "risk": [1260, 2520, 3780],
        #    "beta": [3780],
        #},
    }
    
    def get_available_buckets(cls) -> List[str]:
        """Get list of available bucket names."""
        return list(cls.BUCKETS.keys())
    
    def validate_bucket(cls, bucket: str) -> bool:
        """Validate if bucket name exists in configuration."""
        return bucket in cls.BUCKETS


class FeatureSelector:
    """Feature selector for financial time series data based on investment horizons."""
    
    def __init__(self, config: FeatureBucketConfig = None):
        """
        Initialize the feature selector.
        
        Args:
            config: Configuration object containing bucket definitions.
                   If None, uses default FeatureBucketConfig.
        """
        self.config = config or FeatureBucketConfig()
        logger.info("FeatureSelector initialized")
    
    def _extract_momentum_features(
        self, 
        feature_df: pd.DataFrame, 
        windows: List[int]
    ) -> List[Tuple]:
        """
        Extract momentum features for specified windows.
        
        Args:
            feature_df: DataFrame containing all features
            windows: List of window sizes for momentum features
            
        Returns:
            List of column tuples matching momentum features
        """
        momentum_cols = []
        for window in windows:
            target_pattern = f"mom{window}"
            matching_cols = [
                col for col in feature_df.columns 
                if len(col) > 1 and col[1] == target_pattern
            ]
            momentum_cols.extend(matching_cols)
            logger.debug(f"Found {len(matching_cols)} momentum features for window {window}")
        
        return momentum_cols
    
    def _extract_risk_features(
        self, 
        feature_df: pd.DataFrame, 
        windows: List[int]
    ) -> List[Tuple]:
        """
        Extract risk features (volatility and downside deviation) for specified windows.
        
        Args:
            feature_df: DataFrame containing all features
            windows: List of window sizes for risk features
            
        Returns:
            List of column tuples matching risk features
        """
        risk_cols = []
        for window in windows:
            vol_pattern = f"vol{window}"
            ddown_pattern = f"ddown{window}"
            
            matching_cols = [
                col for col in feature_df.columns 
                if len(col) > 1 and col[1] in {vol_pattern, ddown_pattern}
            ]
            risk_cols.extend(matching_cols)
            logger.debug(f"Found {len(matching_cols)} risk features for window {window}")
        
        return risk_cols
    
    def _extract_beta_features(
        self, 
        feature_df: pd.DataFrame, 
        windows: List[int]
    ) -> List[Tuple]:
        """
        Extract beta features for specified windows.
        
        Args:
            feature_df: DataFrame containing all features
            windows: List of window sizes for beta features
            
        Returns:
            List of column tuples matching beta features
        """
        beta_cols = []
        for window in windows:
            target_pattern = f"beta{window}"
            matching_cols = [
                col for col in feature_df.columns 
                if len(col) > 1 and col[1] == target_pattern
            ]
            beta_cols.extend(matching_cols)
            logger.debug(f"Found {len(matching_cols)} beta features for window {window}")
        
        return beta_cols
    
    def _extract_liquidity_features(self, feature_df: pd.DataFrame) -> List[Tuple]:
        """
        Extract liquidity features (horizon-agnostic turnover features).
        
        Args:
            feature_df: DataFrame containing all features
            
        Returns:
            List of column tuples matching liquidity features
        """
        liquidity_cols = [
            col for col in feature_df.columns 
            if len(col) > 1 and str(col[1]).startswith("turnover")
        ]
        logger.debug(f"Found {len(liquidity_cols)} liquidity features")
        return liquidity_cols
    
    def _deduplicate_columns(self, columns: List[Tuple]) -> List[Tuple]:
        """
        Remove duplicate columns while preserving order.
        
        Args:
            columns: List of column tuples that may contain duplicates
            
        Returns:
            List of unique column tuples in original order
        """
        seen: Set[Tuple] = set()
        ordered: List[Tuple] = []
        
        for col in columns:
            if col not in seen:
                seen.add(col)
                ordered.append(col)
        
        logger.debug(f"Deduplicated {len(columns)} columns to {len(ordered)} unique columns")
        return ordered
    
    def select_features_for_bucket(
        self, 
        feature_df: pd.DataFrame, 
        bucket: str
    ) -> pd.DataFrame:
        """
        Select features for a specific investment horizon bucket.
        
        Args:
            feature_df: DataFrame containing all available features with MultiIndex columns
            bucket: Bucket name (e.g., 'le_5y', 'le_10y', 'ge_15y')
            
        Returns:
            DataFrame with selected features for the specified bucket
            
        Raises:
            ValueError: If bucket name is not valid
            KeyError: If expected feature patterns are not found
        """
        logger.info(f"Selecting features for bucket: {bucket}")
        
        # Validate inputs
        if not self.config.validate_bucket(bucket):
            available_buckets = self.config.get_available_buckets()
            raise ValueError(
                f"Invalid bucket '{bucket}'. Available buckets: {available_buckets}"
            )
        
        if feature_df.empty:
            logger.warning("Empty feature DataFrame provided")
            return pd.DataFrame()
        
        try:
            bucket_config = self.config.BUCKETS[bucket]
            all_columns = []
            
            # Extract momentum features
            momentum_cols = self._extract_momentum_features(
                feature_df, bucket_config["mom"]
            )
            all_columns.extend(momentum_cols)
            
            # Extract risk features (volatility + downside deviation)
            risk_cols = self._extract_risk_features(
                feature_df, bucket_config["risk"]
            )
            all_columns.extend(risk_cols)
            
            # Extract beta features
            beta_cols = self._extract_beta_features(
                feature_df, bucket_config["beta"]
            )
            all_columns.extend(beta_cols)
            
            # Extract liquidity features (horizon-agnostic)
            liquidity_cols = self._extract_liquidity_features(feature_df)
            all_columns.extend(liquidity_cols)
            
            # Remove duplicates while preserving order
            unique_columns = self._deduplicate_columns(all_columns)
            
            if not unique_columns:
                logger.warning(f"No features found for bucket '{bucket}'")
                return pd.DataFrame()
            
            # Select columns from original DataFrame
            selected_features = feature_df.loc[:, unique_columns]
            
            logger.info(
                f"Selected {len(unique_columns)} features for bucket '{bucket}' "
                f"from {len(feature_df.columns)} total features"
            )
            
            return selected_features
            
        except Exception as e:
            logger.error(f"Error selecting features for bucket '{bucket}': {str(e)}")
            raise


def main():
    """Example usage of the FeatureSelector."""
    # This is just an example - in practice, you'd load your actual feature data
    logger.info("Starting feature selection example")
    
    try:
        # Initialize selector
        selector = FeatureSelector()
        
        # Select features for different buckets
        for bucket in FeatureBucketConfig.get_available_buckets():
            selected = selector.select_features_for_bucket(feature_df, bucket)
            print(f"\nBucket '{bucket}': {len(selected.columns)} features selected")
            
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        raise


if __name__ == "__main__":
    main()
