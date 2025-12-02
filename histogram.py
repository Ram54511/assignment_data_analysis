import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load datasets
confirmed = pd.read_csv('time_series_covid19_confirmed_global.csv')
deaths = pd.read_csv('time_series_covid19_deaths_global.csv')
recovered = pd.read_csv('time_series_covid19_recovered_global.csv')

print("Dataset Shapes:")
print(f"Confirmed: {confirmed.shape}")
print(f"Deaths: {deaths.shape}")
print(f"Recovered: {recovered.shape}")

print("\nDataset Columns (first 10):")
print(f"Confirmed columns: {list(confirmed.columns[:10])}...")

print("\nDataset Information:")
print(f"First date column: {confirmed.columns[4]}")
print(f"Last date column: {confirmed.columns[-1]}")
print(f"Number of date columns: {len(confirmed.columns[4:])}")

# Get the latest date data - FIXED: Ensure we're using date columns only
date_columns = confirmed.columns[4:]  # Skip first 4 identifier columns
latest_date = date_columns[-1]

print(f"\nUsing latest date: {latest_date}")

# Calculate global data
total_confirmed = confirmed[latest_date].sum()
total_deaths = deaths[latest_date].sum()
total_recovered = recovered[latest_date].sum()

print(f"\nGlobal Totals (as of {latest_date}):")
print(f"Confirmed Cases: {total_confirmed:,.0f}")
print(f"Deaths: {total_deaths:,.0f}")
print(f"Recovered: {total_recovered:,.0f}")
if total_confirmed > 0:
    print(f"Case Fatality Rate: {(total_deaths/total_confirmed*100):.2f}%")
else:
    print("Case Fatality Rate: N/A (no confirmed cases)")

# Get top 10 countries data
top_countries = confirmed.groupby('Country/Region')[latest_date].sum().nlargest(10)
print("\nTop 10 Countries by Total Cases:")
for country, cases in top_countries.items():
    print(f"{country}: {cases:,.0f}")

# Calculate global daily new cases - FIXED: Use date_columns
global_daily = confirmed[date_columns].sum().diff().reset_index()
global_daily.columns = ['Date', 'New_Cases']
global_daily['Date'] = pd.to_datetime(global_daily['Date'])

# Remove first row (NaN) and identify peaks
global_daily_clean = global_daily.dropna()
peaks = global_daily_clean.nlargest(5, 'New_Cases').copy()
peaks['New_Cases'] = peaks['New_Cases'].astype(int)

print("\nTop 5 Peak Days for Global New Cases:")
print(peaks.to_string(index=False))

# Calculate CFR by country
country_totals = confirmed.groupby('Country/Region')[latest_date].sum()
country_deaths = deaths.groupby('Country/Region')[latest_date].sum()

# Merge and filter out countries with 0 cases
cfr_data = pd.DataFrame({
    'total_cases': country_totals,
    'deaths': country_deaths
}).fillna(0)

# Calculate CFR only for countries with more than 100 cases (for statistical reliability)
cfr_data['cfr'] = cfr_data.apply(
    lambda x: (x['deaths'] / x['total_cases'] * 100) if x['total_cases'] >= 100 else np.nan, 
    axis=1
)

cfr = cfr_data['cfr'].dropna()

if len(cfr) > 0:
    print(f"\nCFR Statistics (for countries with ≥100 cases, N={len(cfr)}):")
    print(f"Mean CFR: {cfr.mean():.2f}%")
    print(f"Median CFR: {cfr.median():.2f}%")
    print(f"Std Deviation: {cfr.std():.2f}%")
    print(f"Range: {cfr.min():.2f}% to {cfr.max():.2f}%")
    
    # Create histogram for CFR distribution
    plt.figure(figsize=(14, 8))
    
    # Create subplot layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Histogram with mean/median lines
    axes[0, 0].hist(cfr, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(cfr.mean(), color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {cfr.mean():.2f}%')
    axes[0, 0].axvline(cfr.median(), color='green', linestyle='--', linewidth=2, 
                      label=f'Median: {cfr.median():.2f}%')
    axes[0, 0].set_title('Distribution of Case Fatality Rate (CFR) by Country', 
                        fontsize=14, fontweight='bold', pad=10)
    axes[0, 0].set_xlabel('Case Fatality Rate (%)', fontsize=12)
    axes[0, 0].set_ylabel('Number of Countries', fontsize=12)
    axes[0, 0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0, 0].legend(fontsize=10)
    
    # Add statistics text box
    stats_text = f'Statistics:\nMean: {cfr.mean():.2f}%\nMedian: {cfr.median():.2f}%\nStd Dev: {cfr.std():.2f}%\nMin: {cfr.min():.2f}%\nMax: {cfr.max():.2f}%\nN = {len(cfr)} countries'
    axes[0, 0].text(0.98, 0.98, stats_text, transform=axes[0, 0].transAxes,
                   fontsize=9, verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Top 10 Countries with Highest CFR
    top_cfr = cfr.nlargest(10)
    bars1 = axes[0, 1].barh(range(len(top_cfr)), top_cfr.values, color='firebrick')
    axes[0, 1].set_yticks(range(len(top_cfr)))
    axes[0, 1].set_yticklabels(top_cfr.index)
    axes[0, 1].set_title('Top 10 Countries with Highest CFR', fontsize=14, fontweight='bold', pad=10)
    axes[0, 1].set_xlabel('Case Fatality Rate (%)', fontsize=12)
    axes[0, 1].set_xlim(0, top_cfr.max() * 1.1)
    
    # Add value labels
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        axes[0, 1].text(width + (width * 0.01), bar.get_y() + bar.get_height()/2,
                       f'{width:.2f}%', va='center', fontsize=9, fontweight='bold')
    
    # 3. Box Plot
    box = axes[1, 0].boxplot(cfr, vert=True, patch_artist=True, 
                            boxprops=dict(facecolor='lightblue'),
                            medianprops=dict(color='red', linewidth=2),
                            whiskerprops=dict(color='black'),
                            capprops=dict(color='black'),
                            flierprops=dict(marker='o', markersize=5, markerfacecolor='red'))
    axes[1, 0].set_title('Box Plot of CFR Distribution', fontsize=14, fontweight='bold', pad=10)
    axes[1, 0].set_ylabel('Case Fatality Rate (%)', fontsize=12)
    axes[1, 0].set_xticks([1])
    axes[1, 0].set_xticklabels(['CFR Distribution'])
    axes[1, 0].scatter(1, cfr.mean(), color='green', s=100, zorder=3, 
                      label=f'Mean: {cfr.mean():.2f}%')
    axes[1, 0].legend()
    
    # 4. Scatter plot: CFR vs Total Cases (log scale)
    # Get data for scatter
    scatter_data = cfr_data[cfr_data['total_cases'] >= 100].copy()
    scatter_data = scatter_data.dropna(subset=['cfr'])
    
    if len(scatter_data) > 0:
        axes[1, 1].scatter(scatter_data['total_cases'], scatter_data['cfr'], 
                          alpha=0.6, color='purple', s=50)
        axes[1, 1].set_xscale('log')
        axes[1, 1].set_title('CFR vs Total Cases (Log Scale)', fontsize=14, fontweight='bold', pad=10)
        axes[1, 1].set_xlabel('Total Cases (Log Scale)', fontsize=12)
        axes[1, 1].set_ylabel('CFR (%)', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        # Highlight top 5 CFR countries
        top5_cfr_countries = scatter_data.nlargest(5, 'cfr')
        for idx, row in top5_cfr_countries.iterrows():
            axes[1, 1].annotate(idx, (row['total_cases'], row['cfr']), 
                              xytext=(5, 5), textcoords='offset points',
                              fontsize=8, fontweight='bold')
    
    plt.suptitle(f'COVID-19 Case Fatality Rate Analysis (as of {latest_date})', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
    
    # Print top CFR countries
    print("\nTop 10 Countries with Highest CFR:")
    for country, rate in top_cfr.items():
        total_cases = int(cfr_data.loc[country, 'total_cases'])
        total_deaths = int(cfr_data.loc[country, 'deaths'])
        print(f"{country}: {rate:.2f}% (Cases: {total_cases:,}, Deaths: {total_deaths:,})")
    
    print(f"\nVisualizations for CFR distribution have been generated.")
    print(f"Countries with ≥100 cases: {len(cfr)}")
else:
    print("\nInsufficient data to calculate meaningful CFR statistics.")
    print(f"Countries with ≥100 cases: {len(cfr)}")

# Additional analysis: Active cases
print("\n" + "="*60)
print("ADDITIONAL ANALYSIS")
print("="*60)

# Calculate active cases globally
active_cases = total_confirmed - total_deaths - total_recovered
print(f"\nGlobal Active Cases: {active_cases:,.0f}")
print(f"Active Cases Rate: {(active_cases/total_confirmed*100):.2f}%")

# Top 10 countries by active cases
country_recovered = recovered.groupby('Country/Region')[latest_date].sum()
active_by_country = (country_totals - country_deaths - country_recovered)
top_active = active_by_country.nlargest(10)

print("\nTop 10 Countries by Active Cases:")
for country, cases in top_active.items():
    print(f"{country}: {cases:,.0f}")

# Time series analysis for top 5 countries
print("\nGenerating time series for top 5 countries...")

top5_countries = top_countries.head(5).index.tolist()
fig, ax = plt.subplots(figsize=(14, 8))

for country in top5_countries:
    country_data = confirmed[confirmed['Country/Region'] == country]
    # Sum across provinces if country has multiple entries
    if len(country_data) > 1:
        country_ts = country_data.iloc[:, 4:].sum()
    else:
        country_ts = country_data.iloc[0, 4:]
    
    dates = pd.to_datetime(country_ts.index)
    ax.plot(dates, country_ts.values, label=country, linewidth=2)

ax.set_title(f'Cumulative COVID-19 Cases - Top 5 Countries', fontsize=16, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Cumulative Cases', fontsize=12)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()

print("\nAnalysis complete!")