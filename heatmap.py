import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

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

# ============================================
# NEW CODE: Generate Choropleth Map for Top 10 Countries
# ============================================

# Create a DataFrame for the top 10 countries
top_countries_df = pd.DataFrame({
    'Country': top_countries.index,
    'Confirmed Cases': top_countries.values
})

# Add country codes for the choropleth map
# Note: Plotly uses ISO Alpha-3 country codes. You might need to adjust country names.
country_code_mapping = {
    'US': 'USA',
    'United Kingdom': 'GBR',
    'Korea, South': 'KOR',
    'Iran': 'IRN',
    'Russia': 'RUS',
    'Brazil': 'BRA',
    'India': 'IND',
    # Add more mappings as needed based on your data
}

# Create a function to get country codes
def get_country_code(country_name):
    # Default mapping for common countries
    default_mapping = {
        'US': 'USA',
        'United States': 'USA',
        'UK': 'GBR',
        'United Kingdom': 'GBR',
        'South Korea': 'KOR',
        'Korea, South': 'KOR',
        'Russia': 'RUS',
        'Brazil': 'BRA',
        'India': 'IND',
        'China': 'CHN',
        'Italy': 'ITA',
        'Spain': 'ESP',
        'Germany': 'DEU',
        'France': 'FRA',
        'Iran': 'IRN',
        'Switzerland': 'CHE',
        'Netherlands': 'NLD',
        'Belgium': 'BEL',
        'Turkey': 'TUR',
        'Canada': 'CAN',
        'Peru': 'PER',
        'Portugal': 'PRT',
        'Sweden': 'SWE',
        'Ireland': 'IRL',
        'Austria': 'AUT',
        'Israel': 'ISR',
        'Japan': 'JPN',
        'Chile': 'CHL',
        'Ecuador': 'ECU',
        'Poland': 'POL',
        'Romania': 'ROU',
        'Pakistan': 'PAK',
        'Mexico': 'MEX',
        'Saudi Arabia': 'SAU',
        'Denmark': 'DNK',
        'Norway': 'NOR',
        'Australia': 'AUS',
        'Czechia': 'CZE',
        'Malaysia': 'MYS',
        'Philippines': 'PHL',
        'Indonesia': 'IDN',
        'Serbia': 'SRB',
        'UAE': 'ARE',
        'Ukraine': 'UKR',
        'Qatar': 'QAT',
        'Singapore': 'SGP',
        'Finland': 'FIN',
        'Dominican Republic': 'DOM',
        'Panama': 'PAN',
        'Colombia': 'COL',
        'Luxembourg': 'LUX',
        'Egypt': 'EGY',
        'Argentina': 'ARG',
        'Thailand': 'THA',
        'Algeria': 'DZA',
        'Morocco': 'MAR',
        'Bangladesh': 'BGD',
        'Greece': 'GRC',
        'Hungary': 'HUN',
        'Kuwait': 'KWT',
        'Bahrain': 'BHR',
        'Croatia': 'HRV',
        'Iceland': 'ISL',
        'Kazakhstan': 'KAZ',
        'Uzbekistan': 'UZB',
        'Estonia': 'EST',
        'Iraq': 'IRQ',
        'New Zealand': 'NZL',
        'Azerbaijan': 'AZE',
        'Armenia': 'ARM',
        'Lithuania': 'LTU',
        'Bosnia and Herzegovina': 'BIH',
        'Slovenia': 'SVN',
        'North Macedonia': 'MKD',
        'Slovakia': 'SVK',
        'Cuba': 'CUB',
        'Hong Kong': 'HKG',
        'Bulgaria': 'BGR',
        'Tunisia': 'TUN',
        'Lebanon': 'LBN',
        'Belarus': 'BLR',
        'Latvia': 'LVA',
        'Cyprus': 'CYP',
        'Andorra': 'AND',
        'Costa Rica': 'CRI',
        'Uruguay': 'URY',
        'Jordan': 'JOR',
        'Georgia': 'GEO',
        'Moldova': 'MDA',
        'San Marino': 'SMR',
        'Malta': 'MLT',
        'Bolivia': 'BOL',
        'Kyrgyzstan': 'KGZ',
        'Senegal': 'SEN',
        'Montenegro': 'MNE',
        'Sri Lanka': 'LKA',
        'Vietnam': 'VNM',
        'Kenya': 'KEN',
        'Guatemala': 'GTM',
        'Venezuela': 'VEN',
        'Mali': 'MLI',
        'Jamaica': 'JAM',
        'El Salvador': 'SLV',
        'Paraguay': 'PRY',
        'Tanzania': 'TZA',
        'Rwanda': 'RWA',
        'Brunei': 'BRN',
        'Cambodia': 'KHM',
        'Madagascar': 'MDG',
        'Trinidad and Tobago': 'TTO',
        'Ethiopia': 'ETH',
        'Gabon': 'GAB',
        'Suriname': 'SUR',
        'Guyana': 'GUY',
        'Haiti': 'HTI',
        'Sierra Leone': 'SLE',
        'Benin': 'BEN',
        'Libya': 'LBY',
        'Mongolia': 'MNG',
        'Zimbabwe': 'ZWE',
        'Angola': 'AGO',
        'Myanmar': 'MMR',
        'Sudan': 'SDN',
        'Syria': 'SYR',
        'Yemen': 'YEM'
    }
    
    # Try to get code from default mapping
    if country_name in default_mapping:
        return default_mapping[country_name]
    
    # Try partial matching for common variations
    for key in default_mapping:
        if key in country_name or country_name in key:
            return default_mapping[key]
    
    # Return None if no match found
    return None

# Add country codes to the DataFrame
top_countries_df['Country_Code'] = top_countries_df['Country'].apply(get_country_code)

print("\nTop 10 Countries DataFrame with Country Codes:")
print(top_countries_df)

# Option 1: Create a world map highlighting top 10 countries
print("\nGenerating Choropleth Map...")

# Create a complete dataset for the map (all countries)
all_countries_confirmed = confirmed.groupby('Country/Region')[latest_date].sum().reset_index()
all_countries_confirmed.columns = ['Country', 'Confirmed Cases']

# Add country codes to the complete dataset
all_countries_confirmed['Country_Code'] = all_countries_confirmed['Country'].apply(get_country_code)

# Filter out countries without codes (optional)
all_countries_confirmed = all_countries_confirmed.dropna(subset=['Country_Code'])

# Create the choropleth map
fig = px.choropleth(
    all_countries_confirmed,
    locations='Country_Code',
    color='Confirmed Cases',
    hover_name='Country',
    color_continuous_scale='Reds',
    title=f'Global COVID-19 Confirmed Cases as of {latest_date}',
    labels={'Confirmed Cases': 'Confirmed Cases'},
    projection='natural earth'
)

# Update layout for better appearance
fig.update_layout(
    geo=dict(
        showframe=False,
        showcoastlines=True,
        projection_type='equirectangular'
    ),
    margin={"r":0,"t":50,"l":0,"b":0}
)

# Show the map
fig.show()

# Option 2: Create a focused map highlighting only top 10 countries
print("\nGenerating Focused Choropleth Map for Top 10 Countries...")

# Create a focused DataFrame for top 10 countries
top_countries_for_map = top_countries_df.dropna(subset=['Country_Code'])

fig2 = px.choropleth(
    top_countries_for_map,
    locations='Country_Code',
    color='Confirmed Cases',
    hover_name='Country',
    color_continuous_scale='Viridis',
    title=f'Top 10 Countries by COVID-19 Cases as of {latest_date}',
    labels={'Confirmed Cases': 'Confirmed Cases'},
    projection='natural earth'
)

# Update layout
fig2.update_layout(
    geo=dict(
        showframe=False,
        showcoastlines=True,
        projection_type='equirectangular'
    ),
    margin={"r":0,"t":50,"l":0,"b":0}
)

fig2.show()

# Option 3: Create a bar chart for top 10 countries (alternative visualization)
print("\nGenerating Bar Chart for Top 10 Countries...")

plt.figure(figsize=(12, 6))
bars = plt.bar(top_countries_df['Country'], top_countries_df['Confirmed Cases'])
plt.title(f'Top 10 Countries by COVID-19 Cases as of {latest_date}', fontsize=16)
plt.xlabel('Country', fontsize=12)
plt.ylabel('Confirmed Cases', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + (height * 0.01),
             f'{int(height):,}', ha='center', va='bottom', fontsize=9)

plt.show()

print("\nVisualizations generated successfully!")