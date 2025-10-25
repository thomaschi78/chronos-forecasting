# Chronos-2 Time Series Forecasting

Complete forecasting solutions with Chronos-2: Zero-shot time series forecasting with multiple deployment options.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

## 🚀 Features

- **Zero-Shot Forecasting:** No training required - works with any time series
- **Uncertainty Quantification:** Probabilistic forecasts with confidence intervals
- **Multiple Deployments:** Gradio, FastAPI, and Streamlit options
- **Production-Ready:** Docker support, comprehensive documentation
- **Real Data Examples:** Population and CO2 emissions forecasting

## 📊 What's Inside

### Forecasting Projects

```
forecasts/
├── population/     # US Population forecasting (1900-2024)
├── emissions/      # US CO2 emissions forecasting (1949-2023)
└── docs/          # Analysis and documentation
```

### Deployment Options

```
deployments/
├── gradio/        # Web interface (Hugging Face Spaces)
├── fastapi/       # REST API (Docker ready)
└── streamlit/     # Interactive dashboard
```

## 🎯 Quick Start

### Run Forecasting Scripts

```bash
# Clone the repository
git clone https://github.com/thomaschi78/chronos-forecasting.git
cd chronos-forecasting

# Install Chronos
pip install git+https://github.com/amazon-science/chronos-forecasting.git

# Run population forecast
python forecasts/population/forecast_population.py

# Run CO2 emissions forecast
python forecasts/emissions/forecast_co2_emissions.py
```

### Deploy in 3 Minutes

**Gradio (Free GPU):**
```bash
cd deployments/gradio && pip install -r requirements.txt && python app.py
```

**Streamlit (Free):**
```bash
cd deployments/streamlit && pip install -r requirements.txt && streamlit run app.py
```

**FastAPI (Production):**
```bash
cd deployments/fastapi && docker-compose up -d
```

## 📖 Documentation

- [Quick Start Guide](deployments/QUICK_START.md) - Deploy in 5 minutes
- [Deployment Comparison](deployments/README.md) - Choose the right platform
- [Population Analysis](forecasts/docs/POPULATION_FORECAST_SUMMARY.md) - Detailed analysis

## 🌟 Deployment Comparison

| Platform | Setup | Free Hosting | GPU | Best For |
|----------|-------|--------------|-----|----------|
| **Gradio** | 3 min | ✅ | ✅ | Demos |
| **Streamlit** | 3 min | ✅ | ❌ | Dashboards |
| **FastAPI** | 10 min | ❌ | ✅ | APIs |

## 💡 Examples

**Population Forecasting**
- 125 years of US Census data (1900-2024)
- 10-year projection: 356.6M by 2034 (+4.86%)

**CO2 Emissions**
- 75 years of EIA data (1949-2023)
- 20.3% reduction since 2007 peak

## 🛠️ Tech Stack

- [Chronos-2](https://github.com/amazon-science/chronos-forecasting) (Amazon Science)
- FastAPI, PyTorch, Gradio, Streamlit
- Docker, Hugging Face Spaces

## 📈 Performance

| Hardware | Time per Forecast |
|----------|------------------|
| CPU | ~60s |
| T4 GPU | ~3s |
| A10G GPU | ~1s |

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE)

## 🙏 Credits

- **Amazon Science** - Chronos-2 model
- **Data Commons** - Open statistical data

---

**Ready to forecast?** See [QUICK_START.md](deployments/QUICK_START.md)

**⭐ Star if useful!**
