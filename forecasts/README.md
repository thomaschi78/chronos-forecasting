# Chronos-2 Forecasting Projects

This directory contains various time series forecasting projects using Amazon's Chronos-2 model.

## Directory Structure

```
forecasts/
├── population/      # Population forecasting projects
├── emissions/       # CO2 emissions forecasting projects
├── docs/           # Documentation and analysis summaries
└── README.md       # This file
```

## Available Forecasts

### 1. Population Forecasting

**Location:** `forecasts/population/`

**Scripts:**
- `forecast_population.py` - Forward forecast of US population (2025-2034)
- `backtest_population.py` - 44-year backtest (1980-2024)
- `backtest_population_short.py` - 20-year backtest (1980-2000)

**Data Source:** US Census Bureau via Data Commons
**Period:** 1900-2024 (125 years)
**Country:** United States

**Key Findings:**
- Current population (2024): 340.1 million
- Forecast (2034): 356.6 million
- Expected growth: +16.5 million (+4.86%)
- Annual growth rate: ~0.49%

**Visualizations:**
- `population_forecast.png` - Forward forecast with confidence intervals
- `population_backtest.png` - 44-year historical validation
- `population_backtest_20yr.png` - 20-year historical validation

**Documentation:** See `forecasts/docs/POPULATION_FORECAST_SUMMARY.md` for comprehensive analysis

---

### 2. CO2 Emissions Forecasting

**Location:** `forecasts/emissions/`

**Scripts:**
- `forecast_co2_emissions.py` - Forward forecast of US CO2 emissions (2024-2033)

**Data Source:** US Energy Information Administration (EIA) via Data Commons
**Period:** 1949-2023 (75 years)
**Country:** United States
**Units:** Million Metric Tonnes of Carbon Dioxide (MMTCD)

**Key Findings:**
- Current emissions (2023): 4,795.4 MMTCD
- Peak emissions (2007): 6,015.7 MMTCD
- Reduction since peak: -20.3%
- Recent trend (2013-2023): Declining
- Notable events:
  - 2007: Peak emissions
  - 2020: COVID-19 sharp drop to 4,585 MMTCD

**Visualizations:**
- `co2_emissions_forecast.png` - Forward forecast with historical context

---

## Model Information

**Model:** Chronos-2 (Amazon Science)
**Repository:** https://github.com/amazon-science/chronos-forecasting
**Architecture:** Transformer-based time series model
**Training:** Pre-trained on diverse time series datasets
**Inference:** Zero-shot forecasting (no fine-tuning needed)

### Model Configuration
- **Device:** CPU (for portability; GPU 10-50x faster)
- **Quantile Predictions:** 10th, 25th, 50th, 75th, 90th percentiles
- **Normalization:** Mean-std standardization
- **Output:** Probabilistic forecasts with uncertainty intervals

---

## Running the Forecasts

### Setup Environment

```bash
# Activate Chronos-2 environment
source chronos2-env/bin/activate
```

### Run Forecasts

```bash
# Population forecasts
python forecasts/population/forecast_population.py
python forecasts/population/backtest_population_short.py
python forecasts/population/backtest_population.py

# CO2 emissions forecasts
python forecasts/emissions/forecast_co2_emissions.py
```

---

## Adding New Forecasts

To add a new forecast topic:

1. Create a new directory under `forecasts/` (e.g., `forecasts/gdp/`)
2. Add your forecasting scripts
3. Generate visualizations (save as PNG)
4. Update this README with the new topic
5. Consider adding detailed documentation to `forecasts/docs/`

### Suggested Topics for Future Forecasts

**Economic Indicators:**
- GDP growth
- Unemployment rate
- Inflation/Consumer Price Index
- Stock market indices

**Climate/Environmental:**
- Temperature trends
- Energy consumption
- Renewable energy adoption
- Deforestation rates

**Public Health:**
- Disease prevalence
- Healthcare spending
- Life expectancy trends
- Hospital capacity

**Business/Industry:**
- Retail sales
- Housing prices
- Manufacturing output
- Technology adoption rates

---

## Forecast Quality Guidelines

Based on forecasting literature and validation results:

**Short-Term (1-5 years):**
- Expected MAPE: 0.5-2%
- Quality: Excellent
- Best for: Operational planning, budgeting

**Medium-Term (5-10 years):**
- Expected MAPE: 2-5%
- Quality: Good
- Best for: Strategic planning, scenario analysis

**Long-Term (10-20 years):**
- Expected MAPE: 5-10%
- Quality: Fair
- Best for: Trend monitoring, baseline scenarios

**Very Long-Term (20+ years):**
- Expected MAPE: 10-20%+
- Quality: Poor to Fair
- Best for: Exploratory analysis only

---

## Key Insights from Validation

### What Chronos-2 Does Well
1. Pattern recognition in historical data
2. Uncertainty quantification (confidence intervals)
3. Short-term accuracy (1-5 years)
4. Trend following with recent data

### Model Limitations
1. Cannot predict structural breaks (policy changes, crises)
2. Accuracy degrades with longer horizons
3. Extrapolation only (assumes future ~ past)
4. No external knowledge (economic factors, policies)

### Recommendations
- Use shorter forecast horizons (update annually)
- Combine with domain expertise
- Generate multiple scenarios
- Validate on out-of-sample data
- Consider hybrid approaches for long-term forecasts

---

## Data Sources

**Data Commons:** https://datacommons.org/
- Integrated data from multiple authoritative sources
- US Census Bureau, EIA, World Bank, WHO, etc.
- Free and open access to statistical data

**MCP Integration:** This project uses the Data Commons MCP server for seamless data access

---

## References

### Papers
- Ansari et al. (2024) "Chronos: Learning the Language of Time Series"
- Amazon Science - Chronos Project

### Documentation
- Chronos-2 GitHub: https://github.com/amazon-science/chronos-forecasting
- Data Commons: https://datacommons.org/

---

**Last Updated:** October 25, 2025
**Created with:** Claude Code + Chronos-2
