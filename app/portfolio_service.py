"""
Portfolio Recommendations Service

A comprehensive ETL and API service for generating portfolio recommendations.
Features:
- Fetches stock prices from yfinance
- Builds technical features (momentum, volatility, downside deviation, beta)
- Loads pre-trained models for scoring
- Constructs risk-adjusted portfolio weights
- Serves recommendations via FastAPI endpoints

Usage:
    Batch mode: python portfolio_service.py --mode batch --root ./data --tickers AAPL,MSFT,GOOGL
    API mode: python portfolio_service.py --mode api --root ./data --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

# Optional FastAPI dependencies (only needed for API mode)
try:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# Configuration Constants
BUCKET_WINDOWS = {
    "le_5y": 756,      # Max trailing window for ≤5 year bucket (trading days)
    "gt_5_to_10y": 2016,  # Max trailing window for 5-10 year bucket (trading days)
}

QUANTILE_THRESHOLDS = {
    "le_5y": 0.70,
    "gt_5_to_10y": 0.60,
}

RISK_PROFILES = {
    # (quantile_adjustment, use_inverse_volatility, gamma, weight_cap)
    "aggressive": (-0.10, False, 1.5, 0.10),
    "balanced": (0.00, True, 1.0, 0.05),
    "conservative": (0.05, True, 0.8, 0.03),
}

TRADING_DAYS_PER_YEAR = 252
BUSINESS_DAY_MULTIPLIER = 1.45  # Approximate conversion from business days to calendar days


# Utility Functions
def ensure_directory_exists(path: Path) -> None:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def business_days_ago(num_days: int) -> datetime:
    """Calculate approximate date N business days ago."""
    calendar_days = int(num_days * BUSINESS_DAY_MULTIPLIER)
    return datetime.today() - timedelta(days=calendar_days)


def optimize_float_dtypes(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert float64 columns to float32 for memory efficiency."""
    for column in dataframe.columns:
        if pd.api.types.is_float_dtype(dataframe[column]):
            dataframe[column] = dataframe[column].astype("float32")
    return dataframe


# Data Classes
@dataclass
class ProjectPaths:
    """Manages file system paths for the project."""
    root: Path
    data: Path
    artifacts: Path
    outputs: Path

    @classmethod
    def from_root(cls, root_path: str | Path) -> ProjectPaths:
        """Create ProjectPaths from root directory."""
        root = Path(root_path)
        return cls(
            root=root,
            data=root / "data",
            artifacts=root / "artifacts",
            outputs=root / "outputs"
        )


@dataclass
class PortfolioConfig:
    """Configuration for portfolio construction."""
    quantile_threshold: float
    use_probability_weighting: bool
    gamma: float
    use_inverse_volatility: bool
    weight_cap: Optional[float]
    minimum_holdings: int = 15
    top_k: Optional[int] = None 


# Core Classes
class PriceDataFetcher:
    """Handles fetching and preprocessing stock price data."""
    
    def __init__(self, lookback_days: int, logger: logging.Logger):
        self.lookback_days = lookback_days
        self.logger = logger

    def fetch_prices(self, tickers: List[str]) -> pd.DataFrame:
        """
        Fetch historical price data for given tickers.
        
        Args:
            tickers: List of stock symbols
            
        Returns:
            DataFrame with dates as index and tickers as columns
        """
        start_date = business_days_ago(self.lookback_days + 30).strftime("%Y-%m-%d")
        end_date = datetime.today().strftime("%Y-%m-%d")
        
        self.logger.info(
            f"Fetching prices from {start_date} to {end_date} for {len(tickers)} tickers"
        )
        
        try:
            # Download data using yfinance
            raw_data = yf.download(
                tickers, 
                start=start_date, 
                end=end_date, 
                auto_adjust=True, 
                progress=False
            )
            
            # Handle multi-index columns (multiple tickers) vs single ticker
            if isinstance(raw_data.columns, pd.MultiIndex):
                prices = raw_data["Close"]
            else:
                prices = raw_data
            
            # Clean and process the data
            prices = (prices
                     .sort_index()
                     .asfreq("B")  # Business day frequency
                     .ffill())     # Forward fill missing values
            
            prices.index.name = "date"
            return optimize_float_dtypes(prices)
            
        except Exception as e:
            self.logger.error(f"Failed to fetch price data: {e}")
            raise


class TechnicalFeatureEngineer:
    """Builds technical features from price data."""
    
    def __init__(self, required_features: List[str], logger: logging.Logger):
        self.required_features = required_features
        self.logger = logger
        self.feature_windows = self._parse_feature_windows(required_features)

    def _parse_feature_windows(self, features: List[str]) -> Dict[str, List[int]]:
        """Parse window sizes from feature names."""
        windows = {
            "mom": [],    # momentum
            "vol": [],    # volatility
            "ddown": [],  # drawdown
            "ddev": [],   # downside deviation
            "beta": [],   # beta
        }
        
        for feature in features:
            if feature.startswith("turnover"):
                continue
                
            for prefix in windows.keys():
                if feature.startswith(prefix):
                    try:
                        window_size = int(feature[len(prefix):])
                        windows[prefix].append(window_size)
                    except ValueError:
                        self.logger.warning(f"Could not parse window size from feature: {feature}")
        
        # Remove duplicates and sort
        for key in windows:
            windows[key] = sorted(set(windows[key]))
        
        return windows

    def build_latest_features(
        self, 
        prices: pd.DataFrame, 
        market_ticker: str = "SPY"
    ) -> pd.DataFrame:
        """
        Build technical features for the most recent date.
        
        Args:
            prices: DataFrame with price data
            market_ticker: Market benchmark ticker for beta calculation
            
        Returns:
            DataFrame with tickers as index and features as columns
        """
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise ValueError("Price data must have DatetimeIndex")
        
        tickers = prices.columns.tolist()
        returns = prices.pct_change().replace([np.inf, -np.inf], np.nan)
        log_prices = np.log(prices)
        
        features = {}
        
        # Momentum features: annualized log returns
        for window in self.feature_windows["mom"]:
            momentum = (log_prices.diff(window)) * (TRADING_DAYS_PER_YEAR / window)
            features[f"mom{window}"] = momentum.iloc[-1]
        
        # Volatility features: annualized standard deviation
        for window in self.feature_windows["vol"]:
            volatility = returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
            features[f"vol{window}"] = volatility.iloc[-1]
        
        # Downside deviation: volatility of negative returns only
        for window in self.feature_windows["ddev"]:
            negative_returns = returns.where(returns < 0, 0.0)
            downside_dev = negative_returns.rolling(window).apply(
                lambda x: np.sqrt((x**2).mean()) if np.any(x != 0) else np.nan, 
                raw=True
            ) * np.sqrt(TRADING_DAYS_PER_YEAR)
            features[f"ddev{window}"] = downside_dev.iloc[-1]
        
        # Maximum drawdown features
        for window in self.feature_windows["ddown"]:
            drawdowns = []
            for ticker in tickers:
                price_series = prices[ticker].iloc[-window:]
                if price_series.isna().all():
                    drawdowns.append(np.nan)
                    continue
                
                cumulative_max = price_series.cummax()
                drawdown = (price_series / cumulative_max).min() - 1.0
                drawdowns.append(drawdown)
            
            features[f"ddown{window}"] = pd.Series(drawdowns, index=tickers)
        
        # Beta features: correlation with market
        if self.feature_windows["beta"]:
            market_returns = returns[market_ticker] if market_ticker in returns.columns else None
            
            if market_returns is None:
                self.logger.warning(f"Market ticker '{market_ticker}' not found. Beta features will be NaN.")
            
            for window in self.feature_windows["beta"]:
                betas = []
                for ticker in tickers:
                    if market_returns is None:
                        betas.append(np.nan)
                        continue
                    
                    ticker_returns = returns[ticker].iloc[-window:]
                    market_window = market_returns.iloc[-window:]
                    
                    # Check for sufficient data and variance
                    if (ticker_returns.isna().any() or market_window.isna().any() or 
                        ticker_returns.std() == 0 or market_window.std() == 0):
                        betas.append(np.nan)
                        continue
                    
                    # Calculate beta as covariance / market variance
                    clean_ticker = ticker_returns.dropna()
                    clean_market = market_window.dropna()
                    
                    if len(clean_ticker) < 10 or len(clean_market) < 10:
                        betas.append(np.nan)
                        continue
                    
                    covariance = np.cov(clean_ticker, clean_market)[0, 1]
                    market_variance = clean_market.var()
                    beta = covariance / (market_variance + 1e-12)
                    betas.append(beta)
                
                features[f"beta{window}"] = pd.Series(betas, index=tickers)
        
        # Assemble feature matrix
        feature_df = pd.DataFrame(features)
        
        # Keep only required features in correct order
        available_features = [f for f in self.required_features if f in feature_df.columns]
        feature_df = feature_df[available_features]
        
        # Handle missing values and outliers
        feature_df = self._clean_features(feature_df)
        
        return optimize_float_dtypes(feature_df)

    def _clean_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Clean features by imputing missing values and handling outliers."""
        # Median imputation for missing values
        medians = features.median(skipna=True)
        features = features.fillna(medians)
        
        # Winsorization to handle outliers
        lower_bound = features.quantile(0.01)
        upper_bound = features.quantile(0.99)
        features = features.clip(lower=lower_bound, upper=upper_bound, axis=1)
        
        return features


class ModelBundle:
    """Manages loading and using trained models."""
    
    def __init__(self, paths: ProjectPaths, bucket: str, logger: logging.Logger):
        self.paths = paths
        self.bucket = bucket
        self.logger = logger
        self.model = None
        self.required_features: List[str] = []

    def load_model(self) -> None:
        """Load the trained model and its metadata."""
        metadata_path = self.paths.artifacts / f"model_meta_{self.bucket}.json"
        model_path = self.paths.artifacts / f"model_{self.bucket}.joblib"
        
        if not metadata_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                f"Missing model artifacts for bucket '{self.bucket}' in {self.paths.artifacts}"
            )
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        self.required_features = list(metadata["kept_features"])
        
        # Load model
        self.model = joblib.load(model_path)
        
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("Loaded model does not support probability prediction")
        
        self.logger.info(
            f"Loaded model for bucket '{self.bucket}' with {len(self.required_features)} features"
        )

    def score_tickers(self, features: pd.DataFrame) -> pd.Series:
        """
        Score tickers using the loaded model.
        
        Args:
            features: DataFrame with tickers as index and features as columns
            
        Returns:
            Series with ticker scores (probabilities)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Ensure features are in the correct order
        feature_matrix = features[self.required_features].values
        probabilities = self.model.predict_proba(feature_matrix)[:, 1].astype("float32")
        
        return pd.Series(probabilities, index=features.index, name="score")


class PortfolioConstructor:
    """Constructs portfolio weights from ticker scores."""
    
    def __init__(self, prices: pd.DataFrame, logger: logging.Logger):
        self.prices = prices
        self.logger = logger
        # Calculate trailing volatility for inverse volatility weighting
        self.trailing_volatility = (
            self.prices.pct_change()
            .rolling(TRADING_DAYS_PER_YEAR)
            .std()
            .iloc[-1]
        )

    def build_portfolio_weights(
        self, 
        scores: pd.Series, 
        config: PortfolioConfig
    ) -> pd.Series:
        """
        Construct portfolio weights from ticker scores.
        
        Args:
            scores: Series with ticker scores
            config: Portfolio construction configuration
            
        Returns:
            Series with portfolio weights
        """
        # Remove missing scores and sort by score
        clean_scores = scores.dropna().sort_values(ascending=False)
        
        if len(clean_scores) < config.minimum_holdings:
            raise ValueError(
                f"Insufficient tickers with scores: {len(clean_scores)} < {config.minimum_holdings}"
            )
        
        # Apply quantile threshold
        threshold = clean_scores.quantile(config.quantile_threshold)
        selected_scores = clean_scores[clean_scores >= threshold]
        
        # Keep at most top-k by score (attractiveness)
        if config.top_k is not None and len (selected_scores) > config.top_k:
            selected_scores = selected_scores.iloc[:config.top_k]
        
        if selected_scores.empty:
            raise ValueError("No tickers selected after applying quantile threshold")
        
        # Calculate base weights
        if config.use_probability_weighting:
            weights = selected_scores ** config.gamma
            weights = weights / weights.sum()
        else:
            # Equal weighting
            weights = pd.Series(1.0 / len(selected_scores), index=selected_scores.index)
        
        # Apply inverse volatility weighting if requested
        if config.use_inverse_volatility:
            volatilities = self.trailing_volatility.reindex(weights.index).abs().fillna(0.20)
            weights = weights / (volatilities + 1e-6)
            weights = weights / weights.sum()
        
        # Apply weight cap if specified
        if config.weight_cap is not None:
            weights = weights.clip(upper=config.weight_cap)
            weights = weights / weights.sum()
        
        return weights.astype("float32")


class BatchETLPipeline:
    """Main ETL pipeline for batch processing."""
    
    def __init__(self, paths: ProjectPaths, bucket: str, logger: logging.Logger):
        self.paths = paths
        self.bucket = bucket
        self.logger = logger

    def _create_portfolio_config(self, risk_profile: str) -> PortfolioConfig:
        """Create portfolio configuration based on risk profile."""
        base_quantile = QUANTILE_THRESHOLDS[self.bucket]
        
        if risk_profile not in RISK_PROFILES:
            self.logger.warning(f"Unknown risk profile '{risk_profile}', using 'balanced'")
            risk_profile = "balanced"
        
        quantile_adj, use_inv_vol, gamma, weight_cap = RISK_PROFILES[risk_profile]
        
        # Ensure quantile stays within reasonable bounds
        final_quantile = np.clip(base_quantile + quantile_adj, 0.50, 0.85)
        
        return PortfolioConfig(
            quantile_threshold=final_quantile,
            use_probability_weighting=False,
            gamma=gamma,
            use_inverse_volatility=use_inv_vol,
            weight_cap=weight_cap,
            minimum_holdings=15
        )

    def run_pipeline(
        self,
        tickers: List[str],
        risk_profile: str = "balanced",
        market_ticker: str = "SPY",
        output_filename: Optional[str] = None,
        top_k: Optional[float] = None # Optional
    ) -> Path:
        """
        Run the complete ETL pipeline.
        
        Args:
            tickers: List of stock symbols to analyze
            risk_profile: Risk profile for portfolio construction
            market_ticker: Market benchmark ticker
            output_filename: Optional custom output filename
            
        Returns:
            Path to the generated CSV file
        """
        ensure_directory_exists(self.paths.outputs)

        # 1. Load model and get required features
        self.logger.info(f"Loading model bundle for bucket: {self.bucket}")
        model_bundle = ModelBundle(self.paths, self.bucket, self.logger)
        model_bundle.load_model()
        
        # 2. Fetch price data
        max_window = BUCKET_WINDOWS[self.bucket]
        price_fetcher = PriceDataFetcher(
            lookback_days=max_window + 60, 
            logger=self.logger
        )
        
        # Include market ticker if needed for beta calculation
        needs_beta = any(f.startswith("beta") for f in model_bundle.required_features)
        ticker_list = list(dict.fromkeys(
            tickers + ([market_ticker] if needs_beta and market_ticker not in tickers else [])
        ))
        
        prices = price_fetcher.fetch_prices(ticker_list)
        
        # 3. Build technical features
        self.logger.info("Building technical features")
        feature_engineer = TechnicalFeatureEngineer(
            model_bundle.required_features, 
            self.logger
        )
        features = feature_engineer.build_latest_features(prices, market_ticker)
        
        # 4. Score tickers
        self.logger.info("Scoring tickers")
        scores = model_bundle.score_tickers(features)
        
        # 5. Construct portfolio
        self.logger.info(f"Constructing portfolio with risk profile: {risk_profile}")
        config = self._create_portfolio_config(risk_profile)
        config.top_k = top_k
        constructor = PortfolioConstructor(prices, self.logger)
        weights = constructor.build_portfolio_weights(scores, config)
        
        # 6. Generate output
        today = datetime.today().strftime("%Y-%m-%d")
        filename = output_filename or f"recommendations_{self.bucket}_{today}.csv"
        output_path = self.paths.outputs / filename
        
        # Create results DataFrame
        results = pd.DataFrame({
            "ticker": weights.index,
            "weight": weights.values,
            "score": scores.reindex(weights.index).values
        }).sort_values("weight", ascending=False)
        
        results.to_csv(output_path, index=False)
        
        self.logger.info(f"Generated recommendations: {output_path} ({len(results)} holdings)")
        return output_path


# FastAPI Application
def create_fastapi_app(paths: ProjectPaths, logger: logging.Logger) -> FastAPI:
    """Create and configure the FastAPI application."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError(
            "FastAPI dependencies not available. Install with: pip install fastapi uvicorn"
        )
    
    app = FastAPI(
        title="Portfolio Recommendation API",
        description="Generate portfolio recommendations based on technical analysis",
        version="1.0.0"
    )

    @app.post("/recommend")
    def generate_recommendations(payload: Dict[str, Any]) -> StreamingResponse:
        """
        Generate portfolio recommendations.
        
        Request body:
        {
            "bucket": "le_5y" | "gt_5_to_10y",
            "tickers": ["AAPL", "MSFT", ...],
            "risk_profile": "aggressive" | "balanced" | "conservative",
            "top_k": 15,
            "constraints": {
                "weight_cap": 0.05,
                "exclude": ["TSLA"]
            }
        }
        """
        try:
            # Parse request
            bucket = payload.get("bucket", "le_5y")
            tickers = payload.get("tickers", [])
            top_k = payload.get("top_k")
            risk_profile = payload.get("risk_profile", "balanced")
            constraints = payload.get("constraints", {})
            
            # Validate inputs
            if bucket not in BUCKET_WINDOWS:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid bucket: {bucket}. Must be one of {list(BUCKET_WINDOWS.keys())}"
                )
            
            if not tickers:
                raise HTTPException(status_code=400, detail="Tickers list cannot be empty")
            
            # Apply exclusions
            excluded_tickers = set(constraints.get("exclude", []))
            filtered_tickers = [t for t in tickers if t not in excluded_tickers]
            
            if not filtered_tickers:
                raise HTTPException(status_code=400, detail="No tickers remaining after exclusions")
            
            # Run ETL pipeline
            etl_pipeline = BatchETLPipeline(paths, bucket, logger)
            output_path = etl_pipeline.run_pipeline(filtered_tickers, risk_profile)
            
            # Apply post-processing constraints
            results_df = pd.read_csv(output_path)
            
            # Apply weight cap override
            weight_cap_override = constraints.get("weight_cap")
            if weight_cap_override is not None:
                results_df["weight"] = np.minimum(results_df["weight"], float(weight_cap_override))
                results_df["weight"] = results_df["weight"] / results_df["weight"].sum()
            
            # Apply top-k constraint
            top_k = payload.get("top_k")
            if top_k is not None:
                results_df = (results_df
                                .sort_values(["weight", "score"], ascending=False)
                                .head(int(top_k))
                )
                results_df["weight"] = results_df["weight"] / results_df["weight"].sum()
            
            # Return CSV response
            csv_buffer = io.StringIO()
            results_df.to_csv(csv_buffer, index=False)
            csv_content = csv_buffer.getvalue()
            
            return StreamingResponse(
                io.StringIO(csv_content),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="recommendations_{bucket}.csv"'
                }
            )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Failed to generate recommendations")
            raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

    @app.get("/health")
    def health_check() -> JSONResponse:
        """Health check endpoint."""
        return JSONResponse({
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "service": "portfolio-recommendations"
        })

    @app.get("/buckets")
    def list_buckets() -> JSONResponse:
        """List available investment horizon buckets."""
        return JSONResponse({
            "buckets": list(BUCKET_WINDOWS.keys()),
            "descriptions": {
                "le_5y": "5 years or less investment horizon",
                "gt_5_to_10y": "5 to 10 years investment horizon"
            }
        })

    @app.get("/risk-profiles")
    def list_risk_profiles() -> JSONResponse:
        """List available risk profiles."""
        return JSONResponse({
            "risk_profiles": list(RISK_PROFILES.keys()),
            "descriptions": {
                "aggressive": "Higher risk tolerance, concentrated positions",
                "balanced": "Moderate risk tolerance, diversified approach",
                "conservative": "Lower risk tolerance, risk-adjusted weighting"
            }
        })

    return app


# Logging Setup
def setup_logger() -> logging.Logger:
    """Configure and return application logger."""
    logger = logging.getLogger("portfolio_service")
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(name)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger


# Main CLI Interface
def main() -> None:
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description="Portfolio Recommendation Service - ETL and API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Batch mode:
    python portfolio_service.py --mode batch --root ./data --tickers AAPL,MSFT,GOOGL
    
  API mode:
    python portfolio_service.py --mode api --root ./data --host 0.0.0.0 --port 8000
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--mode", 
        choices=["batch", "api"], 
        required=True,
        help="Operation mode: batch processing or API server"
    )
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Root directory containing data/, artifacts/, and outputs/ folders"
    )
    
    # Batch mode arguments
    parser.add_argument(
        "--bucket",
        type=str,
        default="le_5y",
        choices=list(BUCKET_WINDOWS.keys()),
        help="Investment horizon bucket"
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Comma-separated list of stock tickers (batch mode only)"
    )
    parser.add_argument(
        "--risk-profile",
        type=str,
        default="balanced",
        choices=list(RISK_PROFILES.keys()),
        help="Risk profile for portfolio construction"
    )
    
    # API mode arguments
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="API server host address"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="API server port"
    )

    # Return top argument
    parser.add_argument(
        "--top_k",
        type=int,
        default = None,
        help="Top K tickers to return for recommendation"
    )
    
    args = parser.parse_args()
    
    # Setup
    paths = ProjectPaths.from_root(args.root)
    ensure_directory_exists(paths.outputs)
    logger = setup_logger()
    
    try:
        if args.mode == "batch":
            # Parse tickers
            ticker_list = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            if not ticker_list:
                logger.error("No tickers provided. Use --tickers AAPL,MSFT,GOOGL")
                return
            
            # Run batch ETL
            logger.info(f"Starting batch processing for {len(ticker_list)} tickers")
            etl_pipeline = BatchETLPipeline(paths, args.bucket, logger)
            output_path = etl_pipeline.run_pipeline(
                ticker_list, 
                risk_profile=args.risk_profile,
                top_k = args.top_k
            )
            logger.info(f"Batch processing complete. Output: {output_path}")
            
        elif args.mode == "api":
            # Start API server
            logger.info(f"Starting API server on {args.host}:{args.port}")
            app = create_fastapi_app(paths, logger)
            uvicorn.run(
                app, 
                host=args.host, 
                port=args.port, 
                log_level="info"
            )
            
    except Exception as e:
        logger.exception(f"Application failed: {e}")
        raise


if __name__ == "__main__":
    main()
