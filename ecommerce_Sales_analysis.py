import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# SECTION 1: LOAD & MERGE

orders = pd.read_csv('olist_orders_dataset.csv')
order_items = pd.read_csv('olist_order_items_dataset.csv')

merged_data = pd.merge(orders, order_items, on='order_id', how='inner')

# SECTION 2: STANDARD EDA

print(merged_data.describe())
print(merged_data.info())
print("Null counts:\n", merged_data.isnull().sum())
print("Duplicate rows:", merged_data.duplicated().sum())

# Convert purchase timestamp to datetime
merged_data['order_purchase_timestamp'] = pd.to_datetime(
    merged_data['order_purchase_timestamp']
)


# SECTION 3: CLEAN

# Drop rows where price or freight_value is missing
null_free_df = merged_data.dropna(subset=['price', 'freight_value'], how='any')

# Drop duplicate order_id rows, keeping first occurrence
# .copy() ensures edited_df is a fully independent DataFrame
edited_df = null_free_df.drop_duplicates(subset='order_id').copy()

# Create total revenue column per order
edited_df['total_revenue'] = edited_df['price'] + edited_df['freight_value']


# SECTION 4: TRANSFORM & AGGREGATE

# Extract month and year from the timestamp
edited_df['month'] = edited_df['order_purchase_timestamp'].dt.month
edited_df['year']  = edited_df['order_purchase_timestamp'].dt.year

# Group by both year and month to avoid merging across years
groupedby_month_year = (
    edited_df
    .groupby(['year', 'month'])
    .agg(total_revenue=('total_revenue', 'sum'),
        order_count=('order_id', 'count'))
    .reset_index()
)

# Create a readable date label for each group e.g. "Jan 2017"
month_names = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
               7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
groupedby_month_year['label'] = (
    groupedby_month_year['month'].map(month_names)
    + ' '
    + groupedby_month_year['year'].astype(str)
)

# Cumulative sum of revenue over time
groupedby_month_year['cumulative_revenue'] = np.cumsum(
    groupedby_month_year['total_revenue']
)

# Percentiles of individual order values
percentiles = np.percentile(edited_df['total_revenue'], [25, 50, 75])
print(f"\n25th percentile: {percentiles[0]:.2f}")
print(f"50th percentile: {percentiles[1]:.2f}")
print(f"75th percentile: {percentiles[2]:.2f}")

# High-value orders: above the 75th percentile
high_value_orders = edited_df[edited_df['total_revenue'] > percentiles[2]]

# Percentage of total revenue contributed by high-value orders
all_orders_total = edited_df['total_revenue'].sum()
high_value_orders_total = high_value_orders['total_revenue'].sum()
high_value_percent = (high_value_orders_total / all_orders_total) * 100
print(f"\nHigh-value orders account for {high_value_percent:.2f}% of total revenue")


# SECTION 5: VISUALIZATION

# --- PLOT 1: Monthly Revenue Line Chart ---
avg_revenue = np.mean(groupedby_month_year['total_revenue'])
x_positions = np.arange(len(groupedby_month_year))

plt.figure(figsize=(14, 5))
plt.plot(x_positions, groupedby_month_year['total_revenue'], color='#248F8D', linewidth=2)
plt.axhline(y=avg_revenue, linestyle='--', linewidth=1, color='red', label='Average Revenue')
plt.xticks(x_positions, groupedby_month_year['label'], rotation=45)
plt.xlabel('Month')
plt.ylabel('Total Revenue')
plt.title('Monthly Revenue Trend')
plt.legend()
plt.tight_layout()
plt.show()


# --- PLOT 2: Top 10 Months — Grouped Bar Chart (Price vs Freight) ---

# Find the top 10 months by order count
top_10_labels = (
    groupedby_month_year
    .sort_values('order_count', ascending=False)
    .head(10)['label']
    .values
)

# Get price and freight sums for those same month-year groups
grouped_price_freight = (
    edited_df
    .groupby(['year', 'month'])
    .agg(price=('price', 'sum'), freight_value=('freight_value', 'sum'))
    .reset_index()
)
grouped_price_freight['label'] = (
    grouped_price_freight['month'].map(month_names)
    + ' '
    + grouped_price_freight['year'].astype(str)
)

top_10_df = grouped_price_freight[grouped_price_freight['label'].isin(top_10_labels)]

indices = np.arange(len(top_10_df))
width = 0.3

plt.figure(figsize=(12, 5))
plt.bar(indices - width/2, top_10_df['price'], width=width, label='Price', color='#248F8D')
plt.bar(indices + width/2, top_10_df['freight_value'], width=width, label='Freight', color='#4B3830')
plt.xticks(indices, top_10_df['label'], rotation=45, ha='right')
plt.xlabel('Month')
plt.ylabel('Revenue')
plt.title('Top 10 Months: Price vs Freight Revenue')
plt.legend()
plt.tight_layout()
plt.show()


# --- PLOT 3: Histogram of Individual Order Values ---
plt.figure(figsize=(10, 5))
plt.hist(edited_df['total_revenue'], bins=30, color='#248F8D', edgecolor='#373F38')
plt.axvline(np.mean(edited_df['total_revenue']), linewidth=2,
            color='#4B3830', linestyle='--', label='Mean Order Value')
plt.xlabel('Order Value (R$)')
plt.ylabel('Frequency')
plt.title('Distribution of Individual Order Values')
plt.legend()
plt.tight_layout()
plt.show()


# --- PLOT 4: Heatmap — Revenue by Month × Year ---
pivot_table = edited_df.pivot_table(
    index='month',
    columns='year',
    values='total_revenue',
    aggfunc='sum'
)

# Replace numeric month index with names for readability
pivot_table.index = [month_names[m] for m in pivot_table.index]

plt.figure(figsize=(10, 7))
sns.heatmap(pivot_table, cmap='rocket', annot=True, fmt='.0f')
plt.xlabel('Year')
plt.ylabel('Month')
plt.title('Total Revenue by Month and Year')
plt.tight_layout()
plt.show()