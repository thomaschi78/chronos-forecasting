# Chronos-2 FastAPI REST API

Production-ready REST API for time series forecasting using Chronos-2.

## Features

- RESTful API endpoints for forecasting
- JSON and CSV data input
- Quantile forecasting for uncertainty estimation
- Docker containerization
- Auto-generated API documentation (OpenAPI/Swagger)
- Health check endpoints
- CORS support for web integration

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
python main.py

# Or use uvicorn directly
uvicorn main:app --reload
```

API will be available at:
- **API:** http://localhost:8000
- **Docs:** http://localhost:8000/docs (Swagger UI)
- **ReDoc:** http://localhost:8000/redoc

### Docker Deployment

```bash
# Build the image
docker build -t chronos-api .

# Run the container
docker run -p 8000:8000 chronos-api

# Or use Docker Compose
docker-compose up -d
```

## API Endpoints

### POST /forecast

Generate forecast from JSON data.

**Request:**
```json
{
  "data": {
    "dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
    "values": [100.0, 105.0, 103.0]
  },
  "context_length": 50,
  "prediction_length": 10,
  "quantile_levels": [0.1, 0.5, 0.9]
}
```

**Response:**
```json
{
  "forecast": [108.5, 110.2, 111.8, ...],
  "quantiles": {
    "0.1": [105.0, 106.5, ...],
    "0.5": [108.5, 110.2, ...],
    "0.9": [112.0, 113.8, ...]
  },
  "context_used": 50,
  "prediction_length": 10,
  "model_device": "cpu"
}
```

### POST /forecast/csv

Generate forecast from CSV file upload.

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/forecast/csv?context_length=50&prediction_length=10" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data.csv"
```

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "chronos_available": true
}
```

### GET /models/info

Get model information.

**Response:**
```json
{
  "model_name": "Chronos-2",
  "model_source": "Amazon Science",
  "device": "cpu",
  "loaded": true,
  "capabilities": {
    "zero_shot": true,
    "quantile_forecasting": true
  }
}
```

## Python Client Example

```python
import requests
import json

# API endpoint
url = "http://localhost:8000/forecast"

# Prepare data
data = {
    "data": {
        "dates": ["2020-01", "2020-02", "2020-03", "2020-04", "2020-05"],
        "values": [100.0, 105.0, 103.0, 108.0, 110.0]
    },
    "context_length": 5,
    "prediction_length": 3,
    "quantile_levels": [0.1, 0.5, 0.9]
}

# Make request
response = requests.post(url, json=data)
result = response.json()

# Extract forecast
median_forecast = result["forecast"]
lower_bound = result["quantiles"]["0.1"]
upper_bound = result["quantiles"]["0.9"]

print(f"Forecast: {median_forecast}")
print(f"90% Confidence Interval: {lower_bound} to {upper_bound}")
```

## JavaScript/TypeScript Client Example

```typescript
const response = await fetch('http://localhost:8000/forecast', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    data: {
      dates: ['2020-01', '2020-02', '2020-03'],
      values: [100.0, 105.0, 103.0]
    },
    context_length: 50,
    prediction_length: 10,
    quantile_levels: [0.1, 0.5, 0.9]
  })
});

const result = await response.json();
console.log('Forecast:', result.forecast);
```

## Deployment Options

### 1. Railway

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login
railway login

# Deploy
railway up
```

### 2. Render

1. Connect your GitHub repository
2. Select "Docker" as environment
3. Set port to 8000
4. Deploy

### 3. Fly.io

```bash
# Install flyctl
curl -L https://fly.io/install.sh | sh

# Launch
flyctl launch

# Deploy
flyctl deploy
```

### 4. Modal

Create `modal_app.py`:
```python
import modal

stub = modal.Stub("chronos-api")

image = modal.Image.debian_slim().pip_install(
    "fastapi",
    "uvicorn",
    "torch",
    "numpy",
    "pandas"
).run_commands(
    "pip install git+https://github.com/amazon-science/chronos-forecasting.git"
)

@stub.function(image=image, gpu="T4")
@modal.asgi_app()
def fastapi_app():
    from main import app
    return app
```

Deploy:
```bash
modal deploy modal_app.py
```

### 5. AWS Lambda (with Mangum)

Add to requirements:
```
mangum
```

Create `lambda_handler.py`:
```python
from mangum import Mangum
from main import app

handler = Mangum(app)
```

## Configuration

### Environment Variables

```bash
# Model configuration
MODEL_PATH=s3://autogluon/chronos-2
DEVICE=cpu  # or cuda

# Server configuration
HOST=0.0.0.0
PORT=8000
WORKERS=4

# CORS (production)
ALLOWED_ORIGINS=https://yourdomain.com
```

### Scaling

For production workloads:

**CPU Inference:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

**GPU Inference:**
- Use 1 worker per GPU
- Set `DEVICE=cuda` environment variable
- Recommended: T4 or A10G GPUs

## Performance

**Inference Time:**
- CPU: ~30-60s per forecast
- T4 GPU: ~3-5s per forecast
- A10G GPU: ~1-2s per forecast

**Throughput (requests/min):**
- CPU (4 workers): ~8-10
- T4 GPU (1 worker): ~12-20
- A10G GPU (1 worker): ~30-60

## Monitoring

### Prometheus Metrics

Add to requirements:
```
prometheus-fastapi-instrumentator
```

Add to `main.py`:
```python
from prometheus_fastapi_instrumentator import Instrumentator

Instrumentator().instrument(app).expose(app)
```

Metrics available at `/metrics`

### Logging

Logs are structured JSON for easy parsing:

```python
import logging
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","message":"%(message)s"}'
)
```

## Security

### Production Checklist

- [ ] Configure CORS for specific origins
- [ ] Add API key authentication
- [ ] Enable HTTPS (use reverse proxy like nginx)
- [ ] Set rate limiting
- [ ] Add input validation
- [ ] Enable request logging
- [ ] Set up monitoring

### Adding API Key Auth

```python
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY = "your-secret-key"
api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key

@app.post("/forecast", dependencies=[Depends(verify_api_key)])
async def forecast(request: ForecastRequest):
    # ... forecast logic
```

## Troubleshooting

### Model Loading Issues

```bash
# Test model loading
python -c "from chronos import BaseChronosPipeline; print('OK')"

# Check disk space (model is ~2GB)
df -h
```

### Memory Issues

- Reduce `context_length`
- Use smaller batch sizes
- Increase container memory limits

### Slow Inference

- Use GPU deployment
- Reduce `quantile_levels`
- Cache frequently requested forecasts

## License

Apache 2.0

## Credits

- **Chronos-2:** Amazon Science
- **Model:** https://github.com/amazon-science/chronos-forecasting
