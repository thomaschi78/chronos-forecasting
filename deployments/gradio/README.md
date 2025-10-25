# Chronos-2 Gradio Web App

Interactive web interface for time series forecasting using Chronos-2.

## Features

- Upload CSV data or use sample datasets
- Zero-shot forecasting (no training required)
- Uncertainty quantification with confidence intervals
- Interactive visualizations
- GPU acceleration support

## Local Development

### Installation

```bash
pip install -r requirements.txt
```

### Run Locally

```bash
python app.py
```

The app will be available at `http://localhost:7860`

## Deploy to Hugging Face Spaces

### Option 1: Using Hugging Face Web Interface

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose:
   - **Space name:** chronos-forecasting
   - **License:** apache-2.0
   - **Space SDK:** Gradio
   - **Space hardware:** CPU Basic (upgrade to GPU for faster inference)
4. Upload files:
   - `app.py`
   - `requirements.txt`
   - `README.md`
5. Your app will automatically build and deploy!

### Option 2: Using Git (Recommended)

```bash
# Clone your Space repository
git clone https://huggingface.co/spaces/YOUR_USERNAME/chronos-forecasting
cd chronos-forecasting

# Copy files
cp app.py requirements.txt README.md YOUR_SPACE_REPO/

# Commit and push
git add .
git commit -m "Initial commit: Chronos-2 forecasting app"
git push
```

## Configuration

### Hardware Selection

In your Space settings, you can choose:

- **CPU Basic** (Free): Good for demos, slower inference
- **CPU Upgrade** ($0.03/hour): Faster CPU inference
- **T4 Small** ($0.60/hour): GPU acceleration, ~10-50x faster
- **A10G Small** ($3.15/hour): Fastest inference

### Environment Variables

No environment variables needed for basic deployment.

## Usage

### CSV Format

Your CSV should have at least 2 columns:
```csv
Date,Value
2020-01-01,100
2020-01-02,105
2020-01-03,103
...
```

### Sample Datasets Included

1. **US Population (1900-2024):** Long-term population trends
2. **US CO2 Emissions (1949-2023):** Environmental data with policy impacts
3. **Monthly Sales (Synthetic):** Seasonal business data

### Parameters

- **Context Length:** Number of historical points to use (10-200)
  - More context = better patterns, but slower inference
  - Recommended: 30-50 for most datasets

- **Prediction Length:** Number of future points to forecast (1-50)
  - Accuracy decreases with longer horizons
  - Recommended: 10-20 for reliable forecasts

## API Access

Gradio automatically provides an API endpoint. After deployment:

```python
from gradio_client import Client

client = Client("YOUR_USERNAME/chronos-forecasting")
result = client.predict(
    csv_file="path/to/data.csv",
    context_length=50,
    prediction_length=10,
    show_uncertainty=True
)
```

## Customization

### Adding New Sample Datasets

Edit the `get_sample_dataset()` function in `app.py`:

```python
datasets = {
    "My Dataset": {
        "years": list(range(2000, 2024)),
        "values": [100, 105, 110, ...]  # Your data
    }
}
```

### Changing Model

To use a different Chronos model variant:

```python
self.pipeline = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",  # Smaller, faster
    # "amazon/chronos-t5-large",  # Larger, more accurate
    device_map=self.device
)
```

## Troubleshooting

### Out of Memory

- Reduce context_length
- Reduce prediction_length
- Use smaller model variant
- Upgrade to larger GPU

### Slow Inference

- Upgrade to GPU hardware
- Reduce quantile levels in code
- Use smaller model variant

### Model Loading Issues

- Check internet connectivity (model downloads from S3)
- Ensure sufficient disk space (~2GB for model)
- Check Hugging Face Spaces logs for errors

## Performance

**Inference Time (approximate):**
- CPU Basic: 30-60 seconds per forecast
- T4 GPU: 3-5 seconds per forecast
- A10G GPU: 1-2 seconds per forecast

## License

Apache 2.0

## Credits

- **Chronos-2:** Amazon Science
- **Model:** https://github.com/amazon-science/chronos-forecasting
- **Paper:** Ansari et al. (2024) "Chronos: Learning the Language of Time Series"
