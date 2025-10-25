#!/usr/bin/env python3
"""
Chronos-2 Time Series Forecasting - FastAPI REST API
Scalable API deployment with Docker support
"""

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import torch
import numpy as np
import pandas as pd
from io import StringIO
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Chronos
try:
    from chronos import BaseChronosPipeline
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    logger.warning("Chronos not installed. API will run in demo mode.")

# Initialize FastAPI app
app = FastAPI(
    title="Chronos-2 Forecasting API",
    description="Zero-shot time series forecasting using Amazon's Chronos-2 model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class TimeSeriesData(BaseModel):
    """Time series data input"""
    dates: List[str] = Field(..., description="List of date strings or indices")
    values: List[float] = Field(..., description="List of time series values")

    class Config:
        schema_extra = {
            "example": {
                "dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
                "values": [100.0, 105.0, 103.0]
            }
        }


class ForecastRequest(BaseModel):
    """Forecast request parameters"""
    data: TimeSeriesData
    context_length: int = Field(50, ge=10, le=500, description="Number of historical points to use")
    prediction_length: int = Field(10, ge=1, le=100, description="Number of future points to forecast")
    quantile_levels: Optional[List[float]] = Field(
        [0.1, 0.25, 0.5, 0.75, 0.9],
        description="Quantile levels for uncertainty estimation"
    )

    class Config:
        schema_extra = {
            "example": {
                "data": {
                    "dates": ["2020-01", "2020-02", "2020-03"],
                    "values": [100.0, 105.0, 103.0]
                },
                "context_length": 50,
                "prediction_length": 10,
                "quantile_levels": [0.1, 0.5, 0.9]
            }
        }


class ForecastResponse(BaseModel):
    """Forecast response"""
    forecast: List[float] = Field(..., description="Median forecast values")
    quantiles: Dict[str, List[float]] = Field(..., description="Quantile forecasts")
    context_used: int = Field(..., description="Actual context length used")
    prediction_length: int = Field(..., description="Number of forecasted points")
    model_device: str = Field(..., description="Device used for inference (cpu/cuda)")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    device: str
    chronos_available: bool


# Global model instance
class ChronosModel:
    """Singleton model wrapper"""

    def __init__(self):
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.loaded = False

    def load(self):
        """Load Chronos-2 model"""
        if self.loaded:
            return

        if not CHRONOS_AVAILABLE:
            logger.warning("Chronos not available. Using demo mode.")
            return

        try:
            logger.info(f"Loading Chronos-2 model on {self.device}...")
            self.pipeline = BaseChronosPipeline.from_pretrained(
                "s3://autogluon/chronos-2",
                device_map=self.device
            )
            self.loaded = True
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def predict(
        self,
        values: np.ndarray,
        prediction_length: int,
        quantile_levels: List[float]
    ):
        """Generate forecast"""

        if not self.loaded and CHRONOS_AVAILABLE:
            self.load()

        if not CHRONOS_AVAILABLE:
            # Demo mode: simple forecast
            return self._demo_predict(values, prediction_length, quantile_levels)

        # Prepare data
        context_tensor = torch.tensor(values, dtype=torch.float32)
        mean = context_tensor.mean()
        std = context_tensor.std()
        context_normalized = (context_tensor - mean) / std
        context_normalized = context_normalized.unsqueeze(0).unsqueeze(0)

        # Generate predictions
        quantiles, mean_pred = self.pipeline.predict_quantiles(
            context_normalized,
            prediction_length=prediction_length,
            quantile_levels=quantile_levels
        )

        # Denormalize
        mean_forecast = mean_pred[0][0].numpy() * std.numpy() + mean.numpy()
        quantile_forecasts = {}
        for i, q in enumerate(quantile_levels):
            quantile_forecasts[str(q)] = (
                quantiles[0][0, :, i].numpy() * std.numpy() + mean.numpy()
            ).tolist()

        return mean_forecast.tolist(), quantile_forecasts

    def _demo_predict(self, values, prediction_length, quantile_levels):
        """Demo mode prediction"""
        recent_trend = np.mean(np.diff(values[-10:]))
        last_value = values[-1]

        mean_forecast = last_value + np.arange(1, prediction_length + 1) * recent_trend
        std = np.std(values)

        quantile_forecasts = {}
        for q in quantile_levels:
            offset = (q - 0.5) * std * 2
            quantile_forecasts[str(q)] = (mean_forecast + offset).tolist()

        return mean_forecast.tolist(), quantile_forecasts


# Initialize model
model = ChronosModel()


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        model.load()
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")


@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Chronos-2 Forecasting API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model.loaded,
        device=model.device,
        chronos_available=CHRONOS_AVAILABLE
    )


@app.post("/forecast", response_model=ForecastResponse)
async def forecast(request: ForecastRequest):
    """
    Generate time series forecast

    - **data**: Time series data with dates and values
    - **context_length**: Number of historical points to use (10-500)
    - **prediction_length**: Number of future points to forecast (1-100)
    - **quantile_levels**: Quantile levels for uncertainty (e.g., [0.1, 0.5, 0.9])

    Returns median forecast and quantile forecasts for uncertainty estimation.
    """

    try:
        # Validate data
        if len(request.data.values) < request.context_length:
            raise HTTPException(
                status_code=400,
                detail=f"Not enough data points. Need at least {request.context_length}, got {len(request.data.values)}"
            )

        # Extract context window
        values = np.array(request.data.values[-request.context_length:])

        # Generate forecast
        mean_forecast, quantile_forecasts = model.predict(
            values,
            request.prediction_length,
            request.quantile_levels
        )

        return ForecastResponse(
            forecast=mean_forecast,
            quantiles=quantile_forecasts,
            context_used=len(values),
            prediction_length=request.prediction_length,
            model_device=model.device
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast error: {e}")
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")


@app.post("/forecast/csv", response_model=ForecastResponse)
async def forecast_csv(
    file: UploadFile = File(...),
    context_length: int = 50,
    prediction_length: int = 10
):
    """
    Generate forecast from CSV file

    Upload a CSV with columns: Date, Value
    """

    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(StringIO(contents.decode('utf-8')))

        if df.shape[1] < 2:
            raise HTTPException(
                status_code=400,
                detail="CSV must have at least 2 columns (Date, Value)"
            )

        # Extract values
        values = df.iloc[:, 1].values[-context_length:]

        # Generate forecast
        quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        mean_forecast, quantile_forecasts = model.predict(
            values,
            prediction_length,
            quantile_levels
        )

        return ForecastResponse(
            forecast=mean_forecast,
            quantiles=quantile_forecasts,
            context_used=len(values),
            prediction_length=prediction_length,
            model_device=model.device
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"CSV forecast error: {e}")
        raise HTTPException(status_code=500, detail=f"CSV forecast failed: {str(e)}")


@app.get("/models/info")
async def model_info():
    """Get model information"""
    return {
        "model_name": "Chronos-2",
        "model_source": "Amazon Science",
        "repository": "https://github.com/amazon-science/chronos-forecasting",
        "device": model.device,
        "loaded": model.loaded,
        "capabilities": {
            "zero_shot": True,
            "quantile_forecasting": True,
            "max_context_length": 500,
            "max_prediction_length": 100
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
