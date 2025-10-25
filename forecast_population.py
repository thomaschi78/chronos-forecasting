#!/usr/bin/env python3
"""
Population Forecasting with Chronos-2
Uses historical population data to forecast future population for a country.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    print("=" * 80)
    print("Population Forecasting with Chronos-2")
    print("=" * 80)

    # Historical population data for United States (1900-2024)
    # Data from Data Commons (US Census)
    years = [
        1900, 1901, 1902, 1903, 1904, 1905, 1906, 1907, 1908, 1909,
        1910, 1911, 1912, 1913, 1914, 1915, 1916, 1917, 1918, 1919,
        1920, 1921, 1922, 1923, 1924, 1925, 1926, 1927, 1928, 1929,
        1930, 1931, 1932, 1933, 1934, 1935, 1936, 1937, 1938, 1939,
        1940, 1941, 1942, 1943, 1944, 1945, 1946, 1947, 1948, 1949,
        1950, 1951, 1952, 1953, 1954, 1955, 1956, 1957, 1958, 1959,
        1960, 1961, 1962, 1963, 1964, 1965, 1966, 1967, 1968, 1969,
        1970, 1971, 1972, 1973, 1974, 1975, 1976, 1977, 1978, 1979,
        1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989,
        1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999,
        2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009,
        2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019,
        2020, 2021, 2022, 2023, 2024
    ]

    population = [
        76094000, 77584000, 79163000, 80632000, 82166000, 83822000, 85450000, 87008000, 88710000, 90490000,
        92407000, 93863000, 95335000, 97225000, 99111000, 100546000, 101961000, 103268000, 103208000, 104514000,
        106461000, 108538000, 110049000, 111947000, 114109000, 115829000, 117397000, 119035000, 120509000, 121767000,
        123076741, 124039648, 124840471, 125578763, 126373773, 127250232, 128053180, 128824829, 129824939, 130879718,
        132122446, 133402471, 134859553, 136739353, 138397345, 139928165, 141388566, 144126071, 146631302, 149188130,
        152271417, 154877889, 157552740, 160184192, 163025854, 165931202, 168903031, 171984130, 174881904, 177829628,
        180671158, 183691481, 186537737, 189241798, 191888791, 194302963, 196560338, 198712056, 200706052, 202676946,
        205052174, 207660677, 209896021, 211908788, 213853928, 215973199, 218035164, 220239425, 222584545, 225055487,
        226542250, 229465744, 231664432, 233792014, 235824908, 237923734, 240132831, 242288936, 244499004, 246819222,
        250131894, 253492503, 256894189, 260255352, 263435673, 266557091, 269667391, 272911760, 276115288, 279294713,
        282162411, 284968955, 287625193, 290107933, 292805298, 295516599, 298379912, 301231207, 304093966, 306771529,
        309327143, 311583481, 313877662, 316059947, 318386329, 320738994, 323071755, 325122128, 326838199, 328329953,
        331526933, 331893745, 333271411, 334914895, 340110988
    ]

    print(f"\n📊 Historical Data:")
    print(f"   Country: United States")
    print(f"   Period: {years[0]} - {years[-1]}")
    print(f"   Data points: {len(population)}")
    print(f"   Latest population ({years[-1]}): {population[-1]:,}")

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
    context_length = 50  # Use last 50 years
    prediction_length = 10  # Forecast 10 years into the future

    # Convert to tensor and normalize
    context_data = population[-context_length:]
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
        print(f"   {year}    {mean_forecast[i]:>11,.0f}   {quantile_forecasts[0.1][i]:>11,.0f}   {quantile_forecasts[0.9][i]:>11,.0f}")

    # Create visualization
    print(f"\n📊 Creating visualization...")

    plt.figure(figsize=(14, 8))

    # Plot historical data
    historical_years = years[-50:]  # Show last 50 years
    historical_pop = population[-50:]
    plt.plot(historical_years, [p/1e6 for p in historical_pop],
             'b-', linewidth=2, label='Historical Data')

    # Plot forecast median
    plt.plot(future_years, [p/1e6 for p in mean_forecast],
             'r--', linewidth=2, label='Forecast (Median)')

    # Plot uncertainty bands
    plt.fill_between(future_years,
                     [p/1e6 for p in quantile_forecasts[0.1]],
                     [p/1e6 for p in quantile_forecasts[0.9]],
                     alpha=0.2, color='red', label='80% Confidence Interval (10th-90th %ile)')

    plt.fill_between(future_years,
                     [p/1e6 for p in quantile_forecasts[0.25]],
                     [p/1e6 for p in quantile_forecasts[0.75]],
                     alpha=0.3, color='red', label='50% Confidence Interval (25th-75th %ile)')

    # Formatting
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Population (Millions)', fontsize=12)
    plt.title('United States Population Forecast using Chronos-2', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)

    # Add vertical line at present
    plt.axvline(x=years[-1], color='gray', linestyle=':', alpha=0.5, label='Present')

    # Save plot
    output_file = 'population_forecast.png'
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved plot to: {output_file}")

    # Display plot
    plt.show()

    print(f"\n" + "=" * 80)
    print("✓ Forecasting complete!")
    print("=" * 80)

    # Summary statistics
    current_pop = population[-1]
    forecast_2034 = mean_forecast[-1]
    growth = forecast_2034 - current_pop
    growth_rate = (growth / current_pop) * 100

    print(f"\n📊 Summary:")
    print(f"   Current population (2024): {current_pop:,.0f}")
    print(f"   Forecast population (2034): {forecast_2034:,.0f}")
    print(f"   Expected growth: {growth:+,.0f} ({growth_rate:+.2f}%)")
    print(f"   Average annual growth: {growth/prediction_length:+,.0f} per year")

    print(f"\n💡 Next steps:")
    print(f"   - Modify the script to forecast other countries")
    print(f"   - Adjust context_length and prediction_length")
    print(f"   - Try with GPU: device_map='cuda' or 'mps'")
    print(f"   - Experiment with different quantile levels")
    print("=" * 80)


if __name__ == '__main__':
    main()
