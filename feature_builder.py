"""
Financial Feature Engineering Pipeline

This module builds financial features from price data including momentum, volatility,
downside deviation and beta to market across multiple time horizons.
"""

import logging
import numpy as np
import pandas as pd
import sys

from utilities.general_utils import ConfigLoader
from utilities.parquet_utils import ParquetManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('./logs/feature_builder.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
TRADING_DAYS_PER_YEAR = 252.0
DEFAULT_WINSORIZE_LOW = 1
DEFAULT_WINSORIZE_HIGH = 99

class FeatureBuilder:
    """Configuration settings for feature engineering pipeline."""
    def __init__(self, config_path: str = './config/config.yml'):
        self.momentum_windows = [63, 126, 252, 756, 1260, 2520, 3780] 
        self.volatility_windows = [63, 252, 756, 1260, 2520, 3780] 
        self.beta_windows = [252, 756, 1260, 2520, 3780] 
        self.config_loader = ConfigLoader()
        self.config = self.config_loader._load_config(config_path)
        self.parquet_manager = ParquetManager()


    def annualize_volatility(self, volatility: pd.Series) -> pd.Series:
        """
        Annualize volatility by scaling with square root of trading days.
        
        Args:
            volatility: Daily volatility series
            
        Returns:
            Annualized volatility series
        """
        return volatility * np.sqrt(TRADING_DAYS_PER_YEAR)


    def calculate_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate simple returns from price data.
        
        Args:
            prices: DataFrame with price data
            
        Returns:
            DataFrame with return data
        """
        logger.info("Calculating returns from price data")
        return prices.pct_change()


    def calculate_momentum(self, prices: pd.DataFrame, window: int) -> pd.DataFrame:
        """
        Calculate momentum as percentage change over specified window.
        
        Args:
            prices: DataFrame with price data
            window: Lookback window in trading days
            
        Returns:
            DataFrame with momentum values
        """
        logger.debug(f"Calculating momentum with {window}-day window")
        return prices.pct_change(window)


    def calculate_rolling_volatility(self, returns: pd.DataFrame, window: int) -> pd.DataFrame:
        """
        Calculate annualized rolling volatility.
        
        Args:
            returns: DataFrame with return data
            window: Rolling window size in trading days
            
        Returns:
            DataFrame with annualized volatility
        """
        logger.debug(f"Calculating rolling volatility with {window}-day window")
        return self.annualize_volatility(returns.rolling(window).std())


    def calculate_downside_deviation(self, returns: pd.DataFrame, window: int) -> pd.DataFrame:
        """
        Calculate annualized downside deviation (volatility of negative returns only).
        
        Args:
            returns: DataFrame with return data
            window: Rolling window size in trading days
            
        Returns:
            DataFrame with downside deviation
        """
        logger.debug(f"Calculating downside deviation with {window}-day window")
        negative_returns = returns.clip(upper=0)
        downside_var = negative_returns.pow(2).rolling(window).mean()
        return self.annualize_volatility(downside_var ** 0.5)

    def calculate_beta_to_market(self, returns: pd.DataFrame, benchmark: pd.Series, window: int) -> pd.DataFrame:
        """
        Calculate rolling beta to market benchmark.
        
        Args:
            returns: DataFrame with asset returns
            benchmark: Series with benchmark returns
            window: Rolling window size in trading days
            
        Returns:
            DataFrame with beta values
        """
        logger.debug(f"Calculating beta to market with {window}-day window")
        covariance = returns.rolling(window).cov(benchmark)
        benchmark_variance = benchmark.rolling(window).var()
        beta = covariance.div(benchmark_variance, axis=0)
        return beta.replace([np.inf, -np.inf], np.nan)


    def winsorize_cross_sectionally(
        self,
        features: pd.DataFrame, 
        lower_percentile: float = 1, 
        upper_percentile: float = 99
    ) -> pd.DataFrame:
        """
        Apply cross-sectional winsorization to features at each date.
        
        Args:
            features: DataFrame with MultiIndex columns (ticker, feature)
            lower_percentile: Lower percentile for clipping
            upper_percentile: Upper percentile for clipping
            
        Returns:
            DataFrame with winsorized features
        """
        logger.info(f"Applying cross-sectional winsorization ({lower_percentile}%-{upper_percentile}%)")
        
        winsorized_features = features.copy()
        feature_names = features.columns.get_level_values("feature").unique()
        
        for feature_name in feature_names:
            feature_data = winsorized_features.xs(feature_name, axis=1, level="feature")
            lower_bound = feature_data.quantile(lower_percentile / 100.0, axis=1)
            upper_bound = feature_data.quantile(upper_percentile / 100.0, axis=1)
            clipped_data = feature_data.clip(lower=lower_bound, upper=upper_bound, axis=0)
            
            for ticker in clipped_data.columns:
                winsorized_features[(ticker, feature_name)] = clipped_data[ticker]
        
        # Sort columns by feature name, then ticker
        sorted_columns = sorted(winsorized_features.columns, key=lambda x: (x[1], x[0]))
        return winsorized_features.reindex(columns=sorted_columns)


    def create_multiindex_feature(self, dataframe: pd.DataFrame, feature_name: str) -> pd.DataFrame:
        """
        Convert DataFrame to MultiIndex format with (ticker, feature) columns.
        
        Args:
            dataframe: Input DataFrame
            feature_name: Name of the feature
            
        Returns:
            DataFrame with MultiIndex columns
        """
        result = dataframe.copy()
        result.columns = pd.MultiIndex.from_tuples(
            [(col, feature_name) for col in dataframe.columns],
            names=["ticker", "feature"]
        )
        return result

    def build_features(self) -> pd.DataFrame:
        """
        Main function to build all financial features.
        
        Returns:
            DataFrame with all computed features
        """
        logger.info("Starting feature engineering pipeline")
        
        # Load data
        logger.info("Loading price data from prices.parquet")
        prices_path = self.config["DATA"] + "/prices.parquet"                
        prices = self.parquet_manager.read_parquet(prices_path)
         

        prices.index.name = "date"
        prices = prices.sort_index()
        
        logger.info(f"Loaded price data: {len(prices)} rows, {len(prices.columns)} tickers")
        logger.info(f"Date range: {prices.index.min().date()} to {prices.index.max().date()}")
    
        returns = self.calculate_returns(prices)
        
        # Determine market benchmark
        if "SPY" in returns.columns:
            benchmark = returns["SPY"]
            logger.info("Using SPY as market benchmark")
        else:
            benchmark = returns.mean(axis=1)
            logger.info("Using equal-weighted index as market benchmark")
        
        # Build feature list
        feature_list = []
        
        # Momentum features
        logger.info("Computing momentum features")
        for window in self.momentum_windows:
            momentum_data = self.calculate_momentum(prices, window)
            feature_list.append(self.create_multiindex_feature(momentum_data, f"mom{window}"))
        
        # Risk features (volatility and downside deviation)
        logger.info("Computing risk features")
        for window in self.volatility_windows:
            vol_data = self.calculate_rolling_volatility(returns, window)
            downside_data = self.calculate_downside_deviation(returns, window)
            
            feature_list.append(self.create_multiindex_feature(vol_data, f"vol{window}"))
            feature_list.append(self.create_multiindex_feature(downside_data, f"ddown{window}"))
        
        # Beta features
        logger.info("Computing beta features")
        for window in self.beta_windows:
            beta_data = self.calculate_beta_to_market(returns, benchmark, window)
            feature_list.append(self.create_multiindex_feature(beta_data, f"beta{window}"))
        
        # Combine all features
        logger.info("Combining all features")
        combined_features = pd.concat(feature_list, axis=1).sort_index(axis=1)
        combined_features = combined_features.dropna(how="all")
        
        # Apply cross-sectional winsorization
        combined_features = self.winsorize_cross_sectionally(
            combined_features,
            DEFAULT_WINSORIZE_LOW,
            DEFAULT_WINSORIZE_HIGH
        )
        
        return combined_features


def main():
    """Main execution function."""
    try:

        feature_builder = FeatureBuilder()
        # Build features
        features = feature_builder.build_features()
        
        # Save results
        save_feature_path = feature_builder.config["DATA"] + "/features.parquet"
        feature_builder.parquet_manager.save_parquet(features, save_feature_path)
        
        # Log summary
        feature_names = sorted(features.columns.get_level_values('feature').unique().tolist())
        logger.info("Successfully saved features to ./data/features.parquet")
        logger.info(f"Features included: {feature_names}")
        logger.info(f"Date range: {features.index.min().date()} to {features.index.max().date()}")
        logger.info(f"Total rows: {len(features)}")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
