import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

df = pd.read_csv('sales_data.csv')
df['Date'] = pd.to_datetime(df['Date'])
daily_revenue = df.groupby('Date')['Total_Revenue'].sum().reset_index()

plt.figure(figsize=(12, 6))
plt.plot(daily_revenue['Date'], daily_revenue['Total_Revenue'], color='#5b8eb8', label='Daily Revenue')

# Highlight July & August (Rainy season dip)
plt.axvspan(pd.to_datetime('2025-07-01'), pd.to_datetime('2025-08-31'), color='lightgray', alpha=0.5, label='Rainy Season (Lower Sales)')

# Highlight December (Festive spike)
december_data = daily_revenue[daily_revenue['Date'].dt.month == 12]
plt.plot(december_data['Date'], december_data['Total_Revenue'], color='orange', label='December Spike')

# Add the Red Dots for bad days (Stochastic Noise)
# We find days where revenue dropped unusually low compared to the average
mean_rev = daily_revenue['Total_Revenue'].mean()
bad_days = daily_revenue[daily_revenue['Total_Revenue'] < (mean_rev * 0.3)]
plt.scatter(bad_days['Date'], bad_days['Total_Revenue'], color='red', zorder=5, label='Random Bad Days')

plt.title('Simulated Daily Revenue (Nigerian Retail SME Context)', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Revenue (₦)', fontsize=12)

# Fix the Y-axis to show normal numbers instead of 1e6
ax = plt.gca()
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))

plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig('sales_trend_final.png', dpi=300)
print("✅ Graph successfully saved!")