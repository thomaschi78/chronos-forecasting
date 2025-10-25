# Chronos-2 Streamlit Dashboard

Beautiful, interactive dashboard for time series forecasting using Chronos-2.

## Features

- 📊 Interactive Plotly visualizations
- 📈 Multiple forecast views (chart, table, analysis)
- 🎨 Modern, responsive UI
- 📥 Download forecasts as CSV
- 🔢 Real-time statistics and metrics
- 📱 Mobile-friendly

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

Dashboard will be available at http://localhost:8501

### Streamlit Cloud Deployment (Free!)

1. **Push to GitHub:**
   ```bash
   git add .
   git commit -m "Add Streamlit dashboard"
   git push
   ```

2. **Deploy to Streamlit Cloud:**
   - Go to https://share.streamlit.io
   - Click "New app"
   - Select your repository
   - Set main file: `deployments/streamlit/app.py`
   - Click "Deploy"

3. **Your app is live!**
   - Free hosting
   - Auto-updates on git push
   - Custom domain support

## Usage

### Upload Your Own Data

CSV format required:
```csv
Date,Value
2020-01-01,100
2020-01-02,105
2020-01-03,103
```

### Sample Datasets

Three built-in datasets:
1. **US Population (1900-2024):** Demographic trends
2. **US CO2 Emissions (1949-2023):** Environmental data
3. **Monthly Sales (Synthetic):** Business forecasting

### Configuration Options

**Context Length** (10-200)
- How many historical points to use
- More data = better patterns, slower inference
- Recommended: 30-50

**Prediction Length** (1-100)
- Number of steps to forecast
- Longer = more uncertainty
- Recommended: 10-20

## Customization

### Adding Sample Datasets

Edit `get_sample_datasets()` in `app.py`:

```python
def get_sample_datasets():
    return {
        "My Dataset": pd.DataFrame({
            "Date": pd.date_range("2020-01", periods=100, freq="M"),
            "Value": your_data_here
        })
    }
```

### Changing Theme

Edit `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#FF4B4B"  # Your brand color
backgroundColor = "#0E1117"  # Dark mode
```

### Custom Logo

Replace the placeholder image URL in `app.py`:

```python
st.image("path/to/your/logo.png", use_column_width=True)
```

## Deployment Options

### 1. Streamlit Cloud (Recommended - Free)

**Pros:**
- Free hosting
- Easy deployment
- Auto-scaling
- Custom domains

**Steps:** See "Quick Start" above

### 2. Heroku

```bash
# Create Procfile
echo "web: streamlit run app.py --server.port=$PORT" > Procfile

# Deploy
heroku create chronos-dashboard
git push heroku main
```

### 3. Docker

Create `Dockerfile`:
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

Build and run:
```bash
docker build -t chronos-dashboard .
docker run -p 8501:8501 chronos-dashboard
```

### 4. AWS/GCP/Azure

Deploy using standard container services or App Platform.

## Configuration

### Environment Variables

```bash
# Streamlit settings
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_HEADLESS=true

# Model settings
CHRONOS_MODEL=s3://autogluon/chronos-2
```

### Secrets Management

For Streamlit Cloud, add secrets in dashboard settings:

```toml
# .streamlit/secrets.toml
[general]
api_key = "your-api-key"
```

Access in code:
```python
import streamlit as st
api_key = st.secrets["general"]["api_key"]
```

## Performance Optimization

### Caching

The model is cached using `@st.cache_resource`:
- Model loaded once on startup
- Persists across sessions
- Automatic invalidation

### Data Caching

Add caching for data loading:

```python
@st.cache_data
def load_data(file):
    return pd.read_csv(file)
```

### Session State

Minimize re-runs using session state:

```python
if 'forecast' not in st.session_state:
    st.session_state.forecast = generate_forecast()
```

## Monitoring

### Usage Analytics

Streamlit Cloud provides built-in analytics:
- Active users
- Page views
- Response times

### Custom Metrics

Add Google Analytics:

```python
# In app.py
import streamlit.components.v1 as components

components.html("""
    <!-- Google Analytics -->
    <script async src="https://www.googletagmanager.com/gtag/js?id=GA_ID"></script>
""")
```

## Troubleshooting

### App Crashes

Check logs in Streamlit Cloud dashboard:
- Settings → Logs

Common issues:
- Out of memory: Reduce context_length
- Model loading: Check internet connectivity
- Slow loading: Consider GPU deployment

### Slow Performance

**Solutions:**
1. Enable caching (`@st.cache_resource`, `@st.cache_data`)
2. Reduce data size
3. Optimize visualizations (fewer data points)
4. Use smaller model variant

### Memory Issues

Streamlit Cloud free tier: 1GB RAM

**Optimizations:**
- Clear cache between forecasts
- Use smaller context windows
- Limit visualization data points

```python
# Clear cache
st.cache_data.clear()
st.cache_resource.clear()
```

## Features Walkthrough

### Tab 1: Visualization
- Interactive Plotly chart
- Zoom, pan, hover tooltips
- Multiple confidence intervals
- Distribution plots

### Tab 2: Forecast Table
- Detailed forecast values
- Quantile predictions
- CSV download button

### Tab 3: Analysis
- Trend analysis
- Uncertainty metrics
- Forecast summary
- Key insights

## Best Practices

### Data Quality
- Ensure consistent time intervals
- Handle missing values
- Remove outliers if needed
- Normalize if necessary

### Forecast Interpretation
- Longer forecasts = more uncertainty
- Check confidence intervals
- Compare with domain knowledge
- Validate with historical data

### User Experience
- Clear parameter descriptions
- Helpful tooltips
- Progress indicators
- Error handling

## Advanced Features

### Multi-Series Forecasting

```python
for column in data.columns[1:]:
    forecast = generate_forecast(data[column])
    st.plotly_chart(create_plot(forecast))
```

### Model Comparison

```python
models = ["chronos-t5-small", "chronos-t5-large"]
for model in models:
    pipeline = load_model(model)
    forecast = generate_forecast(pipeline, data)
    st.write(f"Results from {model}")
```

### Forecast Ensembles

```python
forecasts = []
for _ in range(10):
    forecast = generate_forecast(data)
    forecasts.append(forecast)

ensemble_median = np.median(forecasts, axis=0)
```

## API Integration

Combine with FastAPI for backend:

```python
import requests

api_url = "https://your-api.com/forecast"
response = requests.post(api_url, json=data)
forecast = response.json()

st.plotly_chart(create_plot(forecast))
```

## Mobile Optimization

Streamlit is mobile-responsive by default:
- Collapsible sidebar
- Touch-friendly controls
- Adaptive layouts

Test on mobile:
```bash
streamlit run app.py --server.address=0.0.0.0
# Access from phone: http://YOUR_IP:8501
```

## License

Apache 2.0

## Credits

- **Chronos-2:** Amazon Science
- **Streamlit:** https://streamlit.io
- **Plotly:** https://plotly.com
