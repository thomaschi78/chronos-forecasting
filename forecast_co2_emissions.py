#!/usr/bin/env python3
"""
CO2 Emissions Forecasting with Chronos-2
Uses historical CO2 emissions data to forecast future emissions for the United States.
Data source: US Energy Information Administration via Data Commons
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    print("=" * 80)
    print("CO2 Emissions Forecasting with Chronos-2")
    print("=" * 80)

    # Historical CO2 emissions data for United States (1949-2023)
    # Data from US Energy Information Administration (EIA) via Data Commons
    # Units: Million Metric Tonnes of Carbon Dioxide (MMTCD)
    years = [
        1949, 1950, 1951, 1952, 1953, 1954, 1955, 1956, 1957, 1958, 1959,
        1960, 1961, 1962, 1963, 1964, 1965, 1966, 1967, 1968, 1969,
        1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977, 1978, 1979,
        1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989,
        1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999,
        2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009,
        2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019,
        2020, 2021, 2022, 2023
    ]

    emissions = [
        2206.690829, 2382.046176, 2526.687327, 2473.373964, 2536.892888,
        2422.25256, 2684.786146, 2777.042758, 2756.562392, 2703.188545,
        2807.171174, 2914.008533, 2942.790633, 3064.923181, 3184.516899,
        3316.753148, 3461.741169, 3654.178703, 3749.381715, 3964.523069,
        4134.686706, 4261.307787, 4311.927159, 4532.007774, 4721.984594,
        4561.227063, 4426.421477, 4694.157203, 4835.524743, 4883.910187,
        4946.62713, 4756.327682, 4636.683767, 4404.478373, 4383.991528,
        4612.907919, 4605.409548, 4615.724283, 4775.615628, 4998.282831,
        5084.633189, 5037.974591, 4990.804015, 5088.754566, 5182.035578,
        5262.042104, 5324.415469, 5518.140946, 5589.453934, 5636.862429,
        5700.389375, 5888.730707, 5777.92351, 5820.176507, 5886.568309,
        5993.881691, 6007.148548, 5929.495965, 6015.697399, 5823.274283,
        5403.827705, 5593.815811, 5454.851298, 5236.477943, 5359.016761,
        5414.028471, 5262.200304, 5169.044195, 5131.529178, 5277.882471,
        5146.992591, 4585.24685, 4905.910439, 4940.473622, 4795.36631
    ]

    print(f"\n📊 Historical Data:")
    print(f"   Country: United States")
    print(f"   Source: US Energy Information Administration (EIA)")
    print(f"   Period: {years[0]} - {years[-1]}")
    print(f"   Data points: {len(emissions)}")
    print(f"   Latest emissions ({years[-1]}): {emissions[-1]:,.1f} MMTCD")
    print(f"   Peak emissions (2007): {max(emissions):,.1f} MMTCD")
    print(f"   Reduction since peak: {max(emissions) - emissions[-1]:,.1f} MMTCD ({((max(emissions) - emissions[-1])/max(emissions)*100):.1f}%)")

    # Load Chronos-2 model
    print(f"\n🔄 Loading Chronos-2 model...")
    try:
        from chronos import BaseChronosPipeline

        # Try to use the full model, fall back to dummy model
        model_path = "s3://autogluon/chronos-2"
        try:
            pipeline = BaseChronosPipeline.from_pretrained(
                model_path,
                device_map="cpu"  # Use "mps" for Apple Silicon, "cuda" for NVIDIA GPU
            )
            print(f"   ✓ Loaded full Chronos-2 model from {model_path}")
        except Exception as e:
            print(f"   ⚠ Could not load full model: {e}")
            print(f"   Trying dummy model for testing...")
            dummy_model_path = Path(__file__).parent / "test" / "dummy-chronos2-model"
            pipeline = BaseChronosPipeline.from_pretrained(
                dummy_model_path,
                device_map="cpu"
            )
            print(f"   ✓ Loaded dummy model (predictions will be synthetic)")

    except Exception as e:
        print(f"   ✗ Error loading model: {e}")
        print(f"\nPlease ensure Chronos-2 is installed:")
        print(f"   source chronos2-env/bin/activate")
        print(f"   pip install -e .")
        return

    # Prepare data for forecasting
    # Use the most recent data for context
    context_length = 30  # Use last 30 years (1994-2023)
    prediction_length = 10  # Forecast 10 years into the future

    # Convert to tensor and normalize
    context_data = emissions[-context_length:]
    context_tensor = torch.tensor(context_data, dtype=torch.float32)

    # Normalize the data (important for better predictions)
    mean = context_tensor.mean()
    std = context_tensor.std()
    context_normalized = (context_tensor - mean) / std

    # Reshape for Chronos: (batch_size, num_variates, context_length)
    context_normalized = context_normalized.unsqueeze(0).unsqueeze(0)

    print(f"\n🔮 Generating forecast...")
    print(f"   Context length: {context_length} years ({years[-context_length]} - {years[-1]})")
    print(f"   Prediction length: {prediction_length} years ({years[-1]+1} - {years[-1]+prediction_length})")

    # Generate predictions with quantiles for uncertainty
    quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    quantiles, mean_pred = pipeline.predict_quantiles(
        context_normalized,
        prediction_length=prediction_length,
        quantile_levels=quantile_levels
    )

    # Denormalize predictions
    mean_forecast = mean_pred[0][0].numpy() * std.numpy() + mean.numpy()
    quantile_forecasts = {}
    for i, q in enumerate(quantile_levels):
        quantile_forecasts[q] = quantiles[0][0, :, i].numpy() * std.numpy() + mean.numpy()

    # Generate future years
    future_years = list(range(years[-1] + 1, years[-1] + prediction_length + 1))

    print(f"\n📈 Forecast Results:")
    print(f"\n   Year      Median      10th %ile    90th %ile")
    print(f"   " + "-" * 50)
    for i, year in enumerate(future_years):
        print(f"   {year}    {mean_forecast[i]:>8,.1f}   {quantile_forecasts[0.1][i]:>8,.1f}   {quantile_forecasts[0.9][i]:>8,.1f}")

    # Create visualization
    print(f"\n📊 Creating visualization...")

    plt.figure(figsize=(14, 8))

    # Plot historical data (show all data for CO2 to see the full trend)
    plt.plot(years, emissions, 'b-', linewidth=2, label='Historical Data')

    # Highlight the context window used for prediction
    context_years = years[-context_length:]
    context_emissions = emissions[-context_length:]
    plt.plot(context_years, context_emissions, 'b-', linewidth=3, alpha=0.7, label=f'Context Window ({context_length} years)')

    # Plot forecast median
    plt.plot(future_years, mean_forecast, 'r--', linewidth=2, label='Forecast (Median)')

    # Plot uncertainty bands
    plt.fill_between(future_years,
                     quantile_forecasts[0.1],
                     quantile_forecasts[0.9],
                     alpha=0.2, color='red', label='80% Confidence Interval (10th-90th %ile)')

    plt.fill_between(future_years,
                     quantile_forecasts[0.25],
                     quantile_forecasts[0.75],
                     alpha=0.3, color='red', label='50% Confidence Interval (25th-75th %ile)')

    # Mark significant events
    # Peak emissions (2007)
    peak_year = 2007
    peak_value = emissions[years.index(peak_year)]
    plt.plot(peak_year, peak_value, 'go', markersize=10, label='Peak Emissions (2007)')

    # COVID-19 drop (2020)
    covid_year = 2020
    covid_value = emissions[years.index(covid_year)]
    plt.plot(covid_year, covid_value, 'mo', markersize=10, label='COVID-19 Impact (2020)')

    # Formatting
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('CO2 Emissions (Million Metric Tonnes)', fontsize=12)
    plt.title('United States CO2 Emissions Forecast using Chronos-2', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)

    # Add vertical line at present
    plt.axvline(x=years[-1], color='gray', linestyle=':', alpha=0.5)

    # Add horizontal line at 2007 peak for reference
    plt.axhline(y=peak_value, color='green', linestyle=':', alpha=0.3)

    # Save plot
    output_file = 'co2_emissions_forecast.png'
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved plot to: {output_file}")

    # Display plot
    plt.show()

    print(f"\n" + "=" * 80)
    print("✓ Forecasting complete!")
    print("=" * 80)

    # Summary statistics
    current_emissions = emissions[-1]
    forecast_2033 = mean_forecast[-1]
    change = forecast_2033 - current_emissions
    change_rate = (change / current_emissions) * 100

    print(f"\n📊 Summary:")
    print(f"   Current emissions (2023): {current_emissions:,.1f} MMTCD")
    print(f"   Forecast emissions (2033): {forecast_2033:,.1f} MMTCD")
    print(f"   Expected change: {change:+,.1f} MMTCD ({change_rate:+.2f}%)")
    print(f"   Average annual change: {change/prediction_length:+,.1f} MMTCD per year")

    # Compare to peak
    print(f"\n   Peak emissions (2007): {peak_value:,.1f} MMTCD")
    print(f"   2033 forecast vs peak: {forecast_2033 - peak_value:+,.1f} MMTCD ({((forecast_2033 - peak_value)/peak_value*100):+.1f}%)")

    # Trend analysis
    recent_trend = emissions[-1] - emissions[-10]
    recent_trend_pct = (recent_trend / emissions[-10]) * 100
    print(f"\n📉 Recent Trend (2013-2023):")
    print(f"   10-year change: {recent_trend:+,.1f} MMTCD ({recent_trend_pct:+.1f}%)")
    print(f"   Average annual change: {recent_trend/10:+,.1f} MMTCD per year")

    print(f"\n💡 Insights:")
    print(f"   - US CO2 emissions peaked in 2007 at {peak_value:,.1f} MMTCD")
    print(f"   - Emissions have declined {((peak_value - current_emissions)/peak_value*100):.1f}% since peak")
    print(f"   - Recent trends show {'continued decline' if recent_trend < 0 else 'growth'}")
    print(f"   - COVID-19 caused a sharp drop in 2020 (to {covid_value:,.1f} MMTCD)")
    print(f"   - Forecast suggests {'continued decline' if change < 0 else 'growth'} over next 10 years")

    print(f"\n💡 Next steps:")
    print(f"   - Try forecasting other countries (China, India, Germany)")
    print(f"   - Experiment with different context lengths")
    print(f"   - Compare total emissions vs per-capita emissions")
    print(f"   - Forecast by sector (transportation, power, manufacturing)")
    print("=" * 80)


if __name__ == '__main__':
    main()
