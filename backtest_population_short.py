#!/usr/bin/env python3
"""
Population Forecasting Backtest with Chronos-2 (Shorter Horizon)
Uses historical data up to 1980 to forecast 20 years (1980-2000) and compares with actual data.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    print("=" * 80)
    print("Population Forecasting Backtest with Chronos-2 (20-Year Horizon)")
    print("Training on data up to 1980, forecasting 1980-2000")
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

    # Find the index for 1980 and 2000
    split_year = 1980
    end_year = 2000
    split_idx = years.index(split_year)
    end_idx = years.index(end_year)

    # Split data into training (up to 1980) and test (1981-2000)
    train_years = years[:split_idx+1]
    train_population = population[:split_idx+1]
    test_years = years[split_idx+1:end_idx+1]
    test_population = population[split_idx+1:end_idx+1]

    print(f"\n📊 Data Split:")
    print(f"   Training: {train_years[0]} - {train_years[-1]} ({len(train_population)} points)")
    print(f"   Testing:  {test_years[0]} - {test_years[-1]} ({len(test_population)} points)")
    print(f"   Population in {split_year}: {train_population[-1]:,}")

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
    # Use all training data as context
    context_length = len(train_population)
    prediction_length = len(test_population)  # Forecast 20 years

    print(f"\n🔮 Generating forecast...")
    print(f"   Context length: {context_length} years ({train_years[0]} - {train_years[-1]})")
    print(f"   Prediction length: {prediction_length} years ({test_years[0]} - {test_years[-1]})")

    # Convert to tensor and normalize
    context_tensor = torch.tensor(train_population, dtype=torch.float32)

    # Normalize the data (important for better predictions)
    mean = context_tensor.mean()
    std = context_tensor.std()
    context_normalized = (context_tensor - mean) / std

    # Reshape for Chronos: (batch_size, num_variates, context_length)
    context_normalized = context_normalized.unsqueeze(0).unsqueeze(0)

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

    # Calculate errors
    errors = mean_forecast - np.array(test_population)
    mape = np.mean(np.abs(errors / np.array(test_population))) * 100
    rmse = np.sqrt(np.mean(errors ** 2))

    print(f"\n📈 Forecast vs Actual Comparison:")
    print(f"\n   Year    Forecast     Actual      Error      Error %")
    print(f"   " + "-" * 60)

    # Show every year for the 20-year period
    for i in range(0, len(test_years), 2):  # Show every other year
        year = test_years[i]
        forecast = mean_forecast[i]
        actual = test_population[i]
        error = errors[i]
        error_pct = (error / actual) * 100
        print(f"   {year}   {forecast:>11,.0f}  {actual:>11,.0f}  {error:>+11,.0f}   {error_pct:>+7.2f}%")

    # Show the last year too
    if (len(test_years) - 1) % 2 != 0:
        i = len(test_years) - 1
        year = test_years[i]
        forecast = mean_forecast[i]
        actual = test_population[i]
        error = errors[i]
        error_pct = (error / actual) * 100
        print(f"   {year}   {forecast:>11,.0f}  {actual:>11,.0f}  {error:>+11,.0f}   {error_pct:>+7.2f}%")

    print(f"\n   Overall Metrics:")
    print(f"   MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    print(f"   RMSE (Root Mean Squared Error): {rmse:,.0f}")

    # Create visualization
    print(f"\n📊 Creating visualization...")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Top plot: Forecast vs Actual
    # Plot training data (show last 30 years for context)
    train_show_years = train_years[-30:]
    train_show_pop = train_population[-30:]
    ax1.plot(train_show_years, [p/1e6 for p in train_show_pop],
             'b-', linewidth=2, label='Training Data (Historical)')

    # Plot actual test data
    ax1.plot(test_years, [p/1e6 for p in test_population],
             'g-', linewidth=2, label='Actual Data (Test)', marker='o', markersize=4)

    # Plot forecast median
    ax1.plot(test_years, [p/1e6 for p in mean_forecast],
             'r--', linewidth=2, label='Forecast (Median)', marker='s', markersize=4)

    # Plot uncertainty bands
    ax1.fill_between(test_years,
                     [p/1e6 for p in quantile_forecasts[0.1]],
                     [p/1e6 for p in quantile_forecasts[0.9]],
                     alpha=0.2, color='red', label='80% Confidence Interval')

    ax1.fill_between(test_years,
                     [p/1e6 for p in quantile_forecasts[0.25]],
                     [p/1e6 for p in quantile_forecasts[0.75]],
                     alpha=0.3, color='red', label='50% Confidence Interval')

    # Add vertical line at split
    ax1.axvline(x=split_year, color='gray', linestyle=':', linewidth=2, alpha=0.7)
    ax1.text(split_year, ax1.get_ylim()[1]*0.95, f'  Split: {split_year}',
             verticalalignment='top', fontsize=10)

    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_ylabel('Population (Millions)', fontsize=12)
    ax1.set_title('US Population: Chronos-2 Backtest (Training up to 1980, 20-Year Forecast)',
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Bottom plot: Forecast Error
    error_pct = (errors / np.array(test_population)) * 100
    ax2.plot(test_years, error_pct, 'r-', linewidth=2, label='Forecast Error %', marker='o', markersize=4)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.fill_between(test_years, 0, error_pct, alpha=0.3, color='red')

    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('Forecast Error (%)', fontsize=12)
    ax2.set_title('Forecast Error Over Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)

    # Save plot
    output_file = 'population_backtest_20yr.png'
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved plot to: {output_file}")

    # Display plot
    plt.show()

    print(f"\n" + "=" * 80)
    print("✓ Backtesting complete!")
    print("=" * 80)

    # Summary
    print(f"\n📊 Summary:")
    print(f"   Forecast Quality: ", end="")
    if mape < 5:
        print(f"Excellent (MAPE < 5%)")
    elif mape < 10:
        print(f"Good (MAPE < 10%)")
    elif mape < 15:
        print(f"Fair (MAPE < 15%)")
    else:
        print(f"Poor (MAPE >= 15%)")

    print(f"\n   Key Insights:")
    print(f"   - Training period: {train_years[0]}-{train_years[-1]} ({context_length} years)")
    print(f"   - Test period: {test_years[0]}-{test_years[-1]} ({prediction_length} years)")
    print(f"   - Average annual error: {np.mean(np.abs(errors)):,.0f}")
    print(f"   - Final year ({test_years[-1]}) error: {errors[-1]:+,.0f} ({error_pct[-1]:+.2f}%)")

    # Analyze forecast vs actual differences
    print(f"\n   📉 Why the gap between forecast and actual?")
    print(f"   1. Model trained on 1900-1980 growth patterns")
    print(f"      Avg growth rate 1900-1980: {(train_population[-1] - train_population[0]) / (80 * train_population[0]) * 100:.2f}% per year")
    actual_growth = (test_population[-1] - train_population[-1]) / (20 * train_population[-1]) * 100
    forecast_growth = (mean_forecast[-1] - train_population[-1]) / (20 * train_population[-1]) * 100
    print(f"   2. Actual growth 1980-2000: {actual_growth:.2f}% per year")
    print(f"      Forecast growth 1980-2000: {forecast_growth:.2f}% per year")
    print(f"   3. Difference likely due to:")
    print(f"      - Immigration trends post-1980 (e.g., 1986 Immigration Act)")
    print(f"      - Birth rate changes")
    print(f"      - Economic/demographic shifts the model couldn't anticipate")

    print(f"\n💡 Next steps:")
    print(f"   - Compare with 10-year forecast (1980-1990) for even better accuracy")
    print(f"   - Try different split years (e.g., 1990, 2000)")
    print(f"   - Test on different countries with different demographic patterns")
    print(f"   - Add external covariates (GDP, immigration data) for better predictions")
    print("=" * 80)


if __name__ == '__main__':
    main()
