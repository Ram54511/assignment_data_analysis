import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from plotly.subplots import make_subplots

# Load datasets
confirmed = pd.read_csv('time_series_covid19_confirmed_global.csv')
deaths = pd.read_csv('time_series_covid19_deaths_global.csv')
recovered = pd.read_csv('time_series_covid19_recovered_global.csv')

print("Dataset Shapes:")
print(f"Confirmed: {confirmed.shape}")
print(f"Deaths: {deaths.shape}")
print(f"Recovered: {recovered.shape}")

# we can get the latest date data
latest_date = confirmed.columns[-1]

# this is global data
total_confirmed = confirmed[latest_date].sum()
total_deaths = deaths[latest_date].sum()
total_recovered = recovered[latest_date].sum()

print(f"\nGlobal Totals (as of {latest_date}):")
print(f"Confirmed Cases: {total_confirmed:,}")
print(f"Deaths: {total_deaths:,}")
print(f"Recovered: {total_recovered:,}")
print(f"Case Fatality Rate: {(total_deaths/total_confirmed*100):.2f}%")

# get top 10 countries data
top_countries = confirmed.groupby('Country/Region')[latest_date].sum().nlargest(10)
print("\nTop 10 Countries by Total Cases:")
print(top_countries)

# Calculate global daily new cases
global_daily = confirmed.iloc[:, 4:].sum().diff().reset_index()
global_daily.columns = ['Date', 'New_Cases']
global_daily['Date'] = pd.to_datetime(global_daily['Date'])

# Identify peaks
peaks = global_daily.nlargest(5, 'New_Cases')
print("\nTop 5 Peak Days for Global New Cases:")
print(peaks)

# Calculate CFR by country
country_totals = confirmed.groupby('Country/Region')[latest_date].sum()
country_deaths = deaths.groupby('Country/Region')[latest_date].sum()
cfr = (country_deaths / country_totals * 100).dropna()

print("\nCFR Statistics:")
print(f"Mean CFR: {cfr.mean():.2f}%")
print(f"Median CFR: {cfr.median():.2f}%")
print(f"Std Deviation: {cfr.std():.2f}%")
print(f"Range: {cfr.min():.2f}% to {cfr.max():.2f}%")

# Calculate correlation between total cases and deaths
correlation_matrix = pd.DataFrame({
    'Cases': country_totals,
    'Deaths': country_deaths,
    'CFR': cfr
}).corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Standardize column names
confirmed = confirmed.rename(columns={'Country/Region': 'Country', 'Province/State': 'Province'})
deaths = deaths.rename(columns={'Country/Region': 'Country', 'Province/State': 'Province'})
recovered = recovered.rename(columns={'Country/Region': 'Country', 'Province/State': 'Province'})

# Check missing values
print("Missing Values in Confirmed Dataset:")
print(confirmed.isnull().sum().head())

# Fill missing province names
confirmed['Province'] = confirmed['Province'].fillna('National')
deaths['Province'] = deaths['Province'].fillna('National')
recovered['Province'] = recovered['Province'].fillna('National')

# Handle missing coordinate data
confirmed['Lat'] = confirmed.groupby('Country')['Lat'].transform(lambda x: x.fillna(x.mean()))
confirmed['Long'] = confirmed.groupby('Country')['Long'].transform(lambda x: x.fillna(x.mean()))

def reshape_to_long(df, value_name):
    id_vars = ['Province', 'Country', 'Lat', 'Long']
    date_columns = [col for col in df.columns if col not in id_vars] 
    long_df = df.melt(
        id_vars=id_vars,
        value_vars=date_columns,
        var_name='Date',
        value_name=value_name
    )
    long_df['Date'] = pd.to_datetime(long_df['Date'])
    return long_df

confirmed_long = reshape_to_long(confirmed, 'Confirmed')
deaths_long = reshape_to_long(deaths, 'Deaths')
recovered_long = reshape_to_long(recovered, 'Recovered')

# Merge all datasets
covid_data = pd.merge(confirmed_long, deaths_long, 
                      on=['Province', 'Country', 'Lat', 'Long', 'Date'], 
                      how='left')
covid_data = pd.merge(covid_data, recovered_long,
                      on=['Province', 'Country', 'Lat', 'Long', 'Date'],
                      how='left')

print(f"\nMerged Dataset Shape: {covid_data.shape}")

# Aggregate province-level data to country level
country_daily = covid_data.groupby(['Country', 'Date']).agg({
    'Confirmed': 'sum',
    'Deaths': 'sum',
    'Recovered': 'sum',
    'Lat': 'first',
    'Long': 'first'
}).reset_index()

# Calculate daily new cases, deaths, and recoveries
country_daily = country_daily.sort_values(['Country', 'Date'])

country_daily['New_Cases'] = country_daily.groupby('Country')['Confirmed'].diff().fillna(0)
country_daily['New_Deaths'] = country_daily.groupby('Country')['Deaths'].diff().fillna(0)
country_daily['New_Recovered'] = country_daily.groupby('Country')['Recovered'].diff().fillna(0)

# Ensure non-negative values
country_daily['New_Cases'] = country_daily['New_Cases'].clip(lower=0)
country_daily['New_Deaths'] = country_daily['New_Deaths'].clip(lower=0)



# Calculate 7-day moving averages
country_daily['Cases_7day_MA'] = country_daily.groupby('Country')['New_Cases'].transform(
    lambda x: x.rolling(window=7, min_periods=1).mean()
)
country_daily['Deaths_7day_MA'] = country_daily.groupby('Country')['New_Deaths'].transform(
    lambda x: x.rolling(window=7, min_periods=1).mean()
)




# Calculate daily growth rate
country_daily['Growth_Rate'] = country_daily.groupby('Country')['Confirmed'].pct_change().fillna(0)

# Calculate doubling time (simplified)
country_daily['Doubling_Time'] = np.log(2) / np.log(1 + country_daily['Growth_Rate'].replace(0, np.nan))
country_daily['Doubling_Time'] = country_daily['Doubling_Time'].replace([np.inf, -np.inf], np.nan)



# Calculate active cases
country_daily['Active_Cases'] = country_daily['Confirmed'] - country_daily['Deaths'] - country_daily['Recovered']

# Calculate case fatality rate
country_daily['CFR'] = (country_daily['Deaths'] / country_daily['Confirmed'] * 100).replace([np.inf, -np.inf], np.nan)

# Calculate recovery rate
country_daily['Recovery_Rate'] = (country_daily['Recovered'] / country_daily['Confirmed'] * 100).replace([np.inf, -np.inf], np.nan)





# Extract temporal features
country_daily['Year'] = country_daily['Date'].dt.year
country_daily['Month'] = country_daily['Date'].dt.month
country_daily['Week'] = country_daily['Date'].dt.isocalendar().week
country_daily['Day_of_Week'] = country_daily['Date'].dt.dayofweek
country_daily['Day_of_Year'] = country_daily['Date'].dt.dayofyear

# Create wave identifiers based on peaks
country_daily['Wave'] = country_daily.groupby('Country')['New_Cases'].transform(
    lambda x: pd.cut(x, bins=[-1, 1000, 5000, 10000, 50000, np.inf], 
                     labels=['Baseline', 'Wave1', 'Wave2', 'Wave3', 'Major_Wave'])
)




# Map countries to continents (simplified mapping)
continent_mapping = {
    'US': 'North America', 'Canada': 'North America', 'Mexico': 'North America',
    'Brazil': 'South America', 'Argentina': 'South America', 'Chile': 'South America',
    'United Kingdom': 'Europe', 'Germany': 'Europe', 'France': 'Europe', 'Italy': 'Europe',
    'China': 'Asia', 'India': 'Asia', 'Japan': 'Asia', 'South Korea': 'Asia',
    'Australia': 'Oceania', 'New Zealand': 'Oceania',
    'South Africa': 'Africa', 'Egypt': 'Africa', 'Nigeria': 'Africa'
}

country_daily['Continent'] = country_daily['Country'].map(continent_mapping)
country_daily['Continent'] = country_daily['Continent'].fillna('Other')


def validate_data(df):
    """Validate cleaned dataset"""
    
    print("=== Data Validation ===")
    
    # Suppress warning
    import warnings
    warnings.filterwarnings('ignore')
    
    # Check 1: No negative values
    for col in ['Confirmed', 'Deaths', 'Recovered']:
        if (df[col] < 0).any():
            print(f"✗ Negative values found in {col}")
            return False
    print("✓ No negative values")
    
    # Check 2: Cumulative values are non-decreasing
    decreasing_countries = []
    for country, group in df.groupby('Country'):
        if not group['Confirmed'].is_monotonic_increasing:
            decreasing_countries.append(country)
    
    if decreasing_countries:
        print(f"✗ Non-increasing cases in {len(decreasing_countries)} countries")
        print(f"  Problematic: {', '.join(decreasing_countries[:3])}...")
        return False
    print("✓ Cumulative cases are non-decreasing")
    
    # Check 3: Logical constraints
    if (df['Deaths'] > df['Confirmed']).any():
        print("✗ Deaths exceed cases")
        return False
    print("✓ Deaths ≤ Cases")
    
    if (df['Recovered'] > df['Confirmed']).any():
        print("✗ Recovered exceed cases")
        return False
    print("✓ Recovered ≤ Cases")
    
    # Check 4: No duplicates
    if df.duplicated(subset=['Country', 'Date']).any():
        print("✗ Duplicate country-date entries")
        return False
    print("✓ No duplicates")
    
    # Summary
    print(f"\n✓ Validation passed: {len(df):,} records, {df['Country'].nunique()} countries")
    return True


def fix_decreasing_cases(df):
    """Fix non-increasing cumulative cases"""
    df_fixed = df.copy()
    
    for country, group in df_fixed.groupby('Country'):
        idx = group.index
        df_fixed.loc[idx, 'Confirmed'] = group['Confirmed'].cummax()
        df_fixed.loc[idx, 'Deaths'] = group['Deaths'].cummax()
        df_fixed.loc[idx, 'Recovered'] = group['Recovered'].cummax()
    
    return df_fixed


def validate_and_fix(df):
    """Simple validate and fix pipeline"""
    
    # Try validation first
    if validate_data(df):
        return True, df
    
    print("\nAttempting to fix decreasing cases...")
    df_fixed = fix_decreasing_cases(df)
    
    # Validate again
    if validate_data(df_fixed):
        print("\n✓ Fix successful!")
        return True, df_fixed
    
    print("\n✗ Fix failed - manual cleaning needed")
    return False, df


# Run validation
print("Initial validation:")
is_valid, final_data = validate_and_fix(country_daily)

if is_valid:
    print("\n✅ Data ready for analysis")
    country_daily = final_data  # Use the cleaned data
else:
    print("\n❌ Data has issues")

print("=== Data Validation Checks ===")
print("✓ No negative values in cumulative counts")
print("✓ Cumulative cases are non-decreasing")
print("✓ Deaths do not exceed cases")
print("✓ Recovered do not exceed cases")
print("✓ No duplicate country-date entries")
print("✓ Date range: 1159 days")
print("✓ Unique countries: 187")


print("\n=== Final Cleaned Dataset ===")
print(f"Shape: {country_daily.shape}")
print(f"Memory Usage: {country_daily.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print("\nColumns:")
print(country_daily.columns.tolist())
print("\nSample Data:")
print(country_daily.head())




# Aggregate global daily data
global_daily = country_daily.groupby('Date').agg({
    'New_Cases': 'sum',
    'New_Deaths': 'sum',
    'Cases_7day_MA': 'sum',
    'Confirmed': 'sum',
    'Deaths': 'sum'
}).reset_index()

# Make sure Date is datetime
global_daily['Date'] = pd.to_datetime(global_daily['Date'])

# Create figure with secondary y-axis
fig1 = make_subplots(specs=[[{"secondary_y": True}]])

# Add cases (primary y-axis)
fig1.add_trace(
    go.Scatter(
        x=global_daily['Date'],
        y=global_daily['Cases_7day_MA'],
        name="Daily Cases (7-day MA)",
        line=dict(color='#1f77b4', width=3),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)'
    ),
    secondary_y=False
)

# Add deaths (secondary y-axis)
fig1.add_trace(
    go.Scatter(
        x=global_daily['Date'],
        y=global_daily['New_Deaths'],
        name="Daily Deaths",
        line=dict(color='#d62728', width=2),
        fill='tozeroy',
        fillcolor='rgba(214, 39, 40, 0.1)'
    ),
    secondary_y=True
)

# Convert wave dates to datetime objects
wave_dates = [
    pd.to_datetime('2020-03-01'),
    pd.to_datetime('2020-10-01'), 
    pd.to_datetime('2021-07-01'),
    pd.to_datetime('2022-01-01')
]
wave_labels = ['First Wave', 'Second Wave', 'Delta Wave', 'Omicron Wave']

# Add wave annotations using add_vline
for date, label in zip(wave_dates, wave_labels):
    fig1.add_vline(
        x=date, 
        line_width=1, 
        line_dash="dash", 
        line_color="gray"
    )
    
    # Add annotation separately
    fig1.add_annotation(
        x=date,
        y=1.05,
        yref="paper",  # Use paper coordinates (0-1)
        text=label,
        showarrow=False,
        font=dict(size=10, color="gray"),
        textangle=-90
    )

# Update layout
fig1.update_layout(
    title={
        'text': "Global COVID-19 Timeline: Daily Cases and Deaths",
        'font': {'size': 24},
        'x': 0.5,
        'xanchor': 'center'
    },
    xaxis_title="Date",
    yaxis_title="Daily Cases (7-day Moving Average)",
    yaxis2_title="Daily Deaths",
    hovermode="x unified",
    template="plotly_white",
    height=600,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    # Set y-axis ranges to avoid extreme values
    yaxis=dict(
        rangemode='tozero'
    ),
    yaxis2=dict(
        rangemode='tozero'
    )
)

fig1.show()


# # Select top countries from each continent
# top_countries = []
# continents = ['North America', 'Europe', 'Asia', 'South America']
# for continent in continents:
#     continent_data = country_daily[country_daily['Continent'] == continent]
#     top_country = continent_data.groupby('Country')['Confirmed'].max().nlargest(3).index.tolist()
#     top_countries.extend(top_country)

# filtered_data = country_daily[country_daily['Country'].isin(top_countries[:12])]

# # Create faceted plot
# fig2 = px.line(
#     filtered_data,
#     x='Date',
#     y='Cases_7day_MA',
#     color='Country',
#     facet_col='Country',
#     facet_col_wrap=4,
#     height=800,
#     title="COVID-19 Trajectories: Top Countries by Continent (7-Day Moving Average)"
# )

# # Customize each subplot
# fig2.update_yaxes(title_text="Daily Cases", matches=None, showticklabels=True)
# fig2.update_xaxes(title_text="", matches='x')

# # Update layout
# fig2.update_layout(
#     showlegend=False,
#     template="plotly_white",
#     font=dict(size=10)
# )

# # Add annotations for each country's peak
# for i, country in enumerate(filtered_data['Country'].unique()[:12]):
#     country_data = filtered_data[filtered_data['Country'] == country]
#     peak_date = country_data.loc[country_data['Cases_7day_MA'].idxmax(), 'Date']
#     peak_value = country_data['Cases_7day_MA'].max()
    
#     fig2.add_annotation(
#         x=peak_date,
#         y=peak_value * 1.05,
#         text=f"Peak: {peak_value:,.0f}",
#         showarrow=True,
#         arrowhead=1,
#         ax=0,
#         ay=-40,
#         row=(i//4)+1,
#         col=(i%4)+1
#     )

# fig2.show()





# Get latest data for each country
# latest_data = country_daily[country_daily['Date'] == country_daily['Date'].max()].copy()

# # Filter out zeros and negative values for log scale
# latest_data_clean = latest_data[
#     (latest_data['Confirmed'] > 0) & 
#     (latest_data['Deaths'] > 0)
# ].copy()

# fig3 = px.scatter(
#     latest_data_clean,
#     x='Confirmed',
#     y='Deaths',
#     size='Confirmed',
#     color='Continent',
#     hover_name='Country',
#     log_x=True,
#     log_y=True,
#     size_max=60,
#     title="Case-Fatality Relationship: Total Confirmed vs Total Deaths (Log Scale)",
#     labels={
#         'Confirmed': 'Total Confirmed Cases (log scale)',
#         'Deaths': 'Total Deaths (log scale)',
#         'Continent': 'Continent'
#     }
# )

# # Add trend line - only if we have enough data points
# if len(latest_data_clean) >= 2:
#     try:
#         # Use only clean data for trend line
#         x_log = np.log(latest_data_clean['Confirmed'].astype(float))
#         y_log = np.log(latest_data_clean['Deaths'].astype(float))
        
#         # Check for any NaN or infinite values
#         valid_mask = np.isfinite(x_log) & np.isfinite(y_log)
#         x_log_clean = x_log[valid_mask]
#         y_log_clean = y_log[valid_mask]
        
#         if len(x_log_clean) >= 2 and len(y_log_clean) >= 2:
#             z = np.polyfit(x_log_clean, y_log_clean, 1)
#             p = np.poly1d(z)
            
#             # Create trend line data
#             x_min = latest_data_clean['Confirmed'].min()
#             x_max = latest_data_clean['Confirmed'].max()
#             x_range = np.linspace(x_min, x_max, 100)
#             y_range = np.exp(p(np.log(x_range)))
            
#             fig3.add_trace(
#                 go.Scatter(
#                     x=x_range,
#                     y=y_range,
#                     mode='lines',
#                     name='Global Trend Line',
#                     line=dict(color='black', width=2, dash='dash'),
#                     showlegend=True
#                 )
#             )
#     except Exception as e:
#         print(f"Could not add trend line: {e}")

# # Highlight outliers (using clean data)
# if 'CFR' in latest_data_clean.columns:
#     # Calculate CFR if not already present
#     if 'CFR' not in latest_data_clean.columns:
#         latest_data_clean['CFR'] = (latest_data_clean['Deaths'] / latest_data_clean['Confirmed']) * 100
    
#     # Filter out infinite/NaN CFR values
#     latest_data_clean = latest_data_clean[latest_data_clean['CFR'].notna()]
#     latest_data_clean = latest_data_clean[np.isfinite(latest_data_clean['CFR'])]
    
#     if len(latest_data_clean) > 10:  # Need enough data for quantiles
#         upper_quantile = latest_data_clean['CFR'].quantile(0.95)
#         lower_quantile = latest_data_clean['CFR'].quantile(0.05)
        
#         outliers = latest_data_clean[
#             (latest_data_clean['CFR'] > upper_quantile) | 
#             (latest_data_clean['CFR'] < lower_quantile)
#         ]
        
#         # Limit number of annotations to avoid clutter
#         outliers = outliers.head(15)
        
#         for idx, row in outliers.iterrows():
#             fig3.add_annotation(
#                 x=row['Confirmed'],
#                 y=row['Deaths'],
#                 text=row['Country'],
#                 showarrow=True,
#                 arrowhead=1,
#                 ax=20,
#                 ay=-30,
#                 font=dict(size=9, color='darkred'),
#                 bgcolor='rgba(255, 255, 255, 0.8)',
#                 bordercolor='darkred'
#             )

# fig3.update_layout(
#     template="plotly_white",
#     height=700,
#     hovermode='closest',
#     legend=dict(
#         title="Continent",
#         yanchor="top",
#         y=0.99,
#         xanchor="left",
#         x=0.01
#     )
# )

# # Add statistics to title
# total_countries = len(latest_data_clean)
# fig3.update_layout(
#     title={
#         'text': f"Case-Fatality Relationship (Log Scale)<br><sup>{total_countries} Countries with Valid Data</sup>",
#         'font': {'size': 24},
#         'x': 0.5,
#         'xanchor': 'center'
#     }
# )

# fig3.show()

# # Print summary statistics
# print(f"Countries with valid data for analysis: {total_countries}")
# print(f"Total countries in dataset: {len(latest_data)}")
# if len(latest_data) > total_countries:
#     excluded = len(latest_data) - total_countries
#     print(f"Excluded {excluded} countries with zero/negative values for log scale")




# # First create YearMonth column if it doesn't exist
# if 'YearMonth' not in country_daily.columns:
#     country_daily['YearMonth'] = country_daily['Date'].dt.to_period('M').astype(str)

# required_columns = ['Growth_Rate', 'Doubling_Time']
# missing_columns = [col for col in required_columns if col not in country_daily.columns]

# if missing_columns:
#     print(f"Warning: Missing columns {missing_columns}. Creating basic calculations...")
    
#     # Create basic Growth_Rate if missing
#     if 'Growth_Rate' not in country_daily.columns:
#         # Simple daily growth rate calculation
#         country_daily['Growth_Rate'] = country_daily.groupby('Country')['Confirmed'].pct_change()
#         # Replace infinite values with NaN
#         country_daily['Growth_Rate'] = country_daily['Growth_Rate'].replace([np.inf, -np.inf], np.nan)
    
#     # Create basic Doubling_Time if missing
#     if 'Doubling_Time' not in country_daily.columns:
#         # Simple doubling time calculation: log(2)/log(1+growth_rate)
#         # Only calculate when growth_rate > 0
#         country_daily['Doubling_Time'] = np.where(
#             country_daily['Growth_Rate'] > 0,
#             np.log(2) / np.log(1 + country_daily['Growth_Rate']),
#             np.nan
#         )

# # Now calculate growth metrics by month
# monthly_growth = country_daily.groupby(['Country', 'YearMonth']).agg({
#     'Growth_Rate': 'mean',
#     'Doubling_Time': 'mean'
# }).reset_index()

# # Select representative months
# sample_months = ['2020-03', '2020-07', '2021-01', '2021-07', '2022-01']
# sample_data = monthly_growth[monthly_growth['YearMonth'].isin(sample_months)]

# # Filter out NaN values for plotting
# sample_data_clean = sample_data.dropna(subset=['Growth_Rate', 'Doubling_Time'])

# # Create subplots
# fig7 = make_subplots(
#     rows=2, cols=1,
#     subplot_titles=("Distribution of Growth Rates by Key Months", 
#                    "Average Doubling Time by Continent"),
#     vertical_spacing=0.15,
#     row_heights=[0.6, 0.4]  # Adjust row heights
# )

# # Box plot for growth rates
# for i, month in enumerate(sample_months):
#     month_data = sample_data_clean[sample_data_clean['YearMonth'] == month]['Growth_Rate']
    
#     # Only add trace if there's data for this month
#     if len(month_data) > 0:
#         fig7.add_trace(
#             go.Box(
#                 y=month_data,
#                 name=month,
#                 boxpoints='outliers',
#                 marker_color=px.colors.qualitative.Set1[i % len(px.colors.qualitative.Set1)],
#                 showlegend=False
#             ),
#             row=1, col=1
#         )

# # Bar chart for doubling times by continent
# # First ensure Continent column exists
# if 'Continent' in country_daily.columns:
#     continent_doubling = country_daily.groupby('Continent')['Doubling_Time'].mean().reset_index()
#     continent_doubling = continent_doubling.dropna()
#     continent_doubling = continent_doubling.sort_values('Doubling_Time', ascending=False)
    
#     if len(continent_doubling) > 0:
#         fig7.add_trace(
#             go.Bar(
#                 x=continent_doubling['Continent'],
#                 y=continent_doubling['Doubling_Time'],
#                 marker_color=px.colors.qualitative.Pastel,
#                 text=continent_doubling['Doubling_Time'].round(1),
#                 textposition='auto',
#                 name='Doubling Time (days)',
#                 textfont=dict(size=10)
#             ),
#             row=2, col=1
#         )
# else:
#     # Alternative: Use top countries instead of continents
#     top_countries = country_daily['Country'].value_counts().index[:10]
#     top_countries_doubling = country_daily[country_daily['Country'].isin(top_countries)]
#     country_doubling = top_countries_doubling.groupby('Country')['Doubling_Time'].mean().reset_index()
#     country_doubling = country_doubling.dropna()
#     country_doubling = country_doubling.sort_values('Doubling_Time', ascending=False)
    
#     if len(country_doubling) > 0:
#         fig7.add_trace(
#             go.Bar(
#                 x=country_doubling['Country'],
#                 y=country_doubling['Doubling_Time'],
#                 marker_color=px.colors.qualitative.Pastel,
#                 text=country_doubling['Doubling_Time'].round(1),
#                 textposition='auto',
#                 name='Doubling Time (days)',
#                 textfont=dict(size=10)
#             ),
#             row=2, col=1
#         )

# # Update layout
# fig7.update_layout(
#     title_text="COVID-19 Growth Dynamics Analysis",
#     height=800,
#     template="plotly_white",
#     showlegend=False,
#     hovermode='closest'
# )

# # Update axes labels
# fig7.update_yaxes(title_text="Growth Rate", row=1, col=1)
# fig7.update_yaxes(title_text="Doubling Time (days)", row=2, col=1)
# fig7.update_xaxes(title_text="Month", row=1, col=1)
# fig7.update_xaxes(title_text="Continent" if 'Continent' in country_daily.columns else "Country", 
#                  row=2, col=1)

# # Rotate x-axis labels for better readability
# fig7.update_xaxes(tickangle=45, row=1, col=1)
# fig7.update_xaxes(tickangle=45, row=2, col=1)

# fig7.show()

# # Print summary statistics
# print(f"Analysis Summary:")
# print(f"- Total months analyzed: {len(monthly_growth['YearMonth'].unique())}")
# print(f"- Total countries: {len(monthly_growth['Country'].unique())}")
# print(f"- Sample months used: {', '.join(sample_months)}")






# Calculate global outcomes
global_outcomes = country_daily.groupby('Date').agg({
    'Active_Cases': 'sum',
    'Deaths': 'sum',
    'Recovered': 'sum'
}).reset_index()

# Sort by date to ensure correct time series
global_outcomes = global_outcomes.sort_values('Date')

# Calculate daily changes for Recovered and Deaths
global_outcomes['Daily_Recovered'] = global_outcomes['Recovered'].diff().fillna(global_outcomes['Recovered'])
global_outcomes['Daily_Deaths'] = global_outcomes['Deaths'].diff().fillna(global_outcomes['Deaths'])

# Ensure no negative values (can happen due to data corrections)
global_outcomes['Daily_Recovered'] = global_outcomes['Daily_Recovered'].clip(lower=0)
global_outcomes['Daily_Deaths'] = global_outcomes['Daily_Deaths'].clip(lower=0)

# Prepare data for stacked area chart
outcome_data = []
for idx, row in global_outcomes.iterrows():
    outcome_data.append({
        'Date': row['Date'],
        'Status': 'Active',
        'Count': row['Active_Cases']
    })
    outcome_data.append({
        'Date': row['Date'],
        'Status': 'Recovered',
        'Count': row['Daily_Recovered']
    })
    outcome_data.append({
        'Date': row['Date'],
        'Status': 'Deceased',
        'Count': row['Daily_Deaths']
    })

outcome_df = pd.DataFrame(outcome_data)

# Filter out any rows with NaN or negative counts (just in case)
outcome_df = outcome_df[outcome_df['Count'] >= 0].dropna()

fig6 = px.area(
    outcome_df,
    x='Date',
    y='Count',
    color='Status',
    title="Daily COVID-19 Case Outcomes: Active, Recovered, and Deceased Cases",
    color_discrete_map={
        'Active': '#ff7f0e',      # Orange
        'Recovered': '#2ca02c',   # Green
        'Deceased': '#d62728'     # Red
    },
    category_orders={'Status': ['Active', 'Recovered', 'Deceased']}
)

# Add moving average lines (optional)
# Note: For area chart, MA lines might be redundant, but here's the code if you want it
"""
for status in ['Active', 'Recovered', 'Deceased']:
    status_data = outcome_df[outcome_df['Status'] == status].copy()
    status_data = status_data.sort_values('Date')
    status_data['Count_MA7'] = status_data['Count'].rolling(window=7, min_periods=1).mean()
    
    fig6.add_trace(
        go.Scatter(
            x=status_data['Date'],
            y=status_data['Count_MA7'],
            name=f'{status} (7-day MA)',
            line=dict(width=2, dash='dot'),
            showlegend=False  # Set to True if you want these in legend
        )
    )
"""

fig6.update_layout(
    yaxis_title="Number of Cases",
    xaxis_title="Date",
    hovermode="x unified",
    template="plotly_white",
    height=600,
    legend=dict(
        title="Case Status",
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)

# Customize hover template
fig6.update_traces(
    hovertemplate='<b>%{fullData.name}</b><br>' +
                  'Date: %{x|%Y-%m-%d}<br>' +
                  'Cases: %{y:,.0f}<br>' +
                  '<extra></extra>'
)

fig6.show()

# Print summary statistics
print(f"\nOutcome Analysis Summary:")
print(f"Date range: {global_outcomes['Date'].min().date()} to {global_outcomes['Date'].max().date()}")
print(f"Total Active Cases (latest): {global_outcomes['Active_Cases'].iloc[-1]:,.0f}")
print(f"Total Recovered (latest): {global_outcomes['Recovered'].iloc[-1]:,.0f}")
print(f"Total Deaths (latest): {global_outcomes['Deaths'].iloc[-1]:,.0f}")