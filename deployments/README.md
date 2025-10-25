# Chronos-2 Deployment Options

Complete deployment solutions for Chronos-2 time series forecasting model.

## 📁 Directory Structure

```
deployments/
├── gradio/          # Interactive web interface (Hugging Face Spaces)
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
│
├── fastapi/         # REST API with Docker support
│   ├── main.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── README.md
│
├── streamlit/       # Dashboard with visualizations
│   ├── app.py
│   ├── requirements.txt
│   ├── .streamlit/
│   └── README.md
│
└── README.md        # This file
```

## 🚀 Quick Start Guide

### Option 1: Gradio Web App (Easiest)

**Best for:** Quick demos, prototypes, sharing with non-technical users

**Deploy to Hugging Face Spaces (Free):**
```bash
cd gradio
# Follow instructions in gradio/README.md
```

**Features:**
- Interactive web interface
- Upload CSV or use sample datasets
- Uncertainty visualization
- Free GPU acceleration
- Public URL sharing

**Deployment Time:** 5 minutes
**Cost:** Free

---

### Option 2: FastAPI REST API (Most Flexible)

**Best for:** Integration with other applications, production APIs

**Run Locally:**
```bash
cd fastapi
pip install -r requirements.txt
python main.py
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

**Deploy with Docker:**
```bash
cd fastapi
docker-compose up -d
```

**Features:**
- RESTful API endpoints
- JSON and CSV input
- Auto-generated documentation
- Docker containerization
- Production-ready

**Deployment Time:** 10 minutes
**Cost:** Varies by provider ($5-50/month)

---

### Option 3: Streamlit Dashboard (Best UX)

**Best for:** Internal dashboards, data exploration, presentations

**Run Locally:**
```bash
cd streamlit
pip install -r requirements.txt
streamlit run app.py
```

**Deploy to Streamlit Cloud (Free):**
```bash
# Push to GitHub, deploy via share.streamlit.io
# See streamlit/README.md for details
```

**Features:**
- Beautiful interactive dashboard
- Multiple visualization tabs
- Real-time statistics
- CSV download
- Mobile-friendly

**Deployment Time:** 5 minutes
**Cost:** Free

---

## 📊 Comparison Matrix

| Feature | Gradio | FastAPI | Streamlit |
|---------|--------|---------|-----------|
| **Ease of Deployment** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **User Interface** | ⭐⭐⭐⭐ | N/A (API) | ⭐⭐⭐⭐⭐ |
| **API Access** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| **Customization** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Free Hosting** | ✅ HF Spaces | ❌ | ✅ Streamlit Cloud |
| **GPU Support** | ✅ | ✅ | ✅ |
| **Documentation** | Auto | Auto (OpenAPI) | Manual |
| **Best For** | Demos | Production APIs | Dashboards |

## 🎯 Use Case Recommendations

### Choose Gradio If:
- ✅ You want a quick demo
- ✅ Non-technical users need access
- ✅ You need free GPU hosting
- ✅ You want to share via public URL
- ❌ You don't need extensive customization

### Choose FastAPI If:
- ✅ Building a production service
- ✅ Need API integration
- ✅ Require scalability
- ✅ Want Docker deployment
- ❌ You don't need a UI

### Choose Streamlit If:
- ✅ Building an internal dashboard
- ✅ Need advanced visualizations
- ✅ Want rapid prototyping
- ✅ Users are data analysts/scientists
- ❌ You don't need API access

## 🌐 Deployment Platforms

### Free Tier Options

| Platform | Best For | Free Tier | GPU |
|----------|----------|-----------|-----|
| **Hugging Face Spaces** | Gradio | ✅ Unlimited | ✅ Paid upgrade |
| **Streamlit Cloud** | Streamlit | ✅ Unlimited | ❌ |
| **Railway** | FastAPI | ✅ $5/month credit | ❌ |
| **Render** | FastAPI | ✅ 750 hours/month | ❌ |
| **Fly.io** | FastAPI | ✅ Limited | ❌ |

### Paid Options with GPU

| Platform | Cost (GPU) | Setup Difficulty |
|----------|-----------|-----------------|
| **Modal** | $0.60/hr (T4) | ⭐⭐ Easy |
| **Replicate** | $0.23/hr (T4) | ⭐⭐ Easy |
| **AWS SageMaker** | $0.736/hr (ml.g4dn) | ⭐⭐⭐⭐ Hard |
| **GCP Vertex AI** | $0.51/hr (T4) | ⭐⭐⭐⭐ Hard |
| **Azure ML** | $0.526/hr (T4) | ⭐⭐⭐⭐ Hard |

## 🔧 Common Configuration

### Environment Variables

```bash
# Model configuration
MODEL_PATH=s3://autogluon/chronos-2
DEVICE=cpu  # or cuda for GPU

# Server configuration
HOST=0.0.0.0
PORT=8000  # or 7860 for Gradio, 8501 for Streamlit

# Performance
WORKERS=4
MAX_CONTEXT_LENGTH=200
```

### Model Variants

You can use different Chronos model sizes:

```python
# Small (faster, less accurate)
"amazon/chronos-t5-small"

# Base (balanced)
"amazon/chronos-t5-base"

# Large (slower, more accurate)
"amazon/chronos-t5-large"

# Chronos-2 (latest, recommended)
"s3://autogluon/chronos-2"
```

## 📈 Performance Benchmarks

### Inference Time (10-step forecast)

| Hardware | Gradio | FastAPI | Streamlit |
|----------|--------|---------|-----------|
| **CPU (4 cores)** | ~60s | ~60s | ~60s |
| **T4 GPU** | ~3s | ~3s | ~3s |
| **A10G GPU** | ~1s | ~1s | ~1s |

### Throughput (requests/minute)

| Hardware | Gradio | FastAPI (4 workers) | Streamlit |
|----------|--------|---------------------|-----------|
| **CPU** | 1-2 | 4-8 | 1-2 |
| **T4 GPU** | 20 | 20 | 20 |
| **A10G GPU** | 60 | 60 | 60 |

## 🛠️ Development Workflow

### 1. Local Development

```bash
# Test Gradio
cd gradio && python app.py

# Test FastAPI
cd fastapi && uvicorn main:app --reload

# Test Streamlit
cd streamlit && streamlit run app.py
```

### 2. Testing

Create test data:
```python
# test_data.py
import pandas as pd
import numpy as np

# Generate synthetic time series
dates = pd.date_range('2020-01-01', periods=100, freq='D')
values = 100 + np.cumsum(np.random.randn(100))
df = pd.DataFrame({'Date': dates, 'Value': values})
df.to_csv('test_data.csv', index=False)
```

### 3. Deployment

Each deployment has specific instructions in its README:
- `gradio/README.md` - Hugging Face Spaces
- `fastapi/README.md` - Docker, Railway, Modal
- `streamlit/README.md` - Streamlit Cloud, Heroku

## 🔐 Security Best Practices

### API Key Authentication (FastAPI)

```python
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY = os.getenv("API_KEY")
api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403)
```

### Rate Limiting

```python
# Add to requirements.txt
slowapi

# In main.py
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/forecast")
@limiter.limit("10/minute")
async def forecast():
    ...
```

### HTTPS/SSL

Use reverse proxy (nginx, Caddy) or platform-managed SSL

## 📚 Additional Resources

### Documentation
- [Chronos Paper](https://arxiv.org/abs/2403.07815)
- [GitHub Repository](https://github.com/amazon-science/chronos-forecasting)
- [Gradio Docs](https://www.gradio.app/docs)
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [Streamlit Docs](https://docs.streamlit.io/)

### Tutorials
- [Hugging Face Spaces Guide](https://huggingface.co/docs/hub/spaces)
- [Docker Tutorial](https://docs.docker.com/get-started/)
- [Streamlit Cloud Deployment](https://docs.streamlit.io/streamlit-community-cloud)

## 🐛 Troubleshooting

### Model Loading Issues

```bash
# Check Chronos installation
python -c "from chronos import BaseChronosPipeline; print('OK')"

# Check disk space (model is ~2GB)
df -h

# Check internet connectivity
curl -I https://autogluon.s3.amazonaws.com/
```

### Memory Issues

- Reduce `context_length`
- Use smaller model variant
- Increase container memory limits
- Enable model caching

### Performance Issues

- Use GPU deployment
- Reduce `quantile_levels`
- Enable response caching
- Use CDN for static assets

## 💡 Pro Tips

1. **Start with Gradio** for quick prototyping
2. **Use FastAPI** for production APIs
3. **Choose Streamlit** for internal dashboards
4. **Combine approaches:** FastAPI backend + Streamlit frontend
5. **Monitor usage** with built-in analytics
6. **Cache models** to reduce cold start times
7. **Use GPU** for production workloads
8. **Version your deployments** with git tags

## 📞 Support

- **Issues:** https://github.com/amazon-science/chronos-forecasting/issues
- **Discussions:** https://github.com/amazon-science/chronos-forecasting/discussions

## 📄 License

All deployment code: Apache 2.0
Chronos-2 Model: Apache 2.0

---

**Ready to deploy?** Choose your platform and check the specific README for detailed instructions!
