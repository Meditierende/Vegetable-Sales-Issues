import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
import warnings
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    df = pd.read_excel(r"C:\Users\陈瑜倩\Desktop\C题\合并数据.xlsx")
    print("数据加载成功，共{}条记录".format(len(df)))
except Exception as e:
    print("数据加载失败:", e)
    exit()
df['日期'] = pd.to_datetime(df['日期'])
df['销售小时'] = pd.to_datetime(df['扫码销售时间']).dt.hour
df['月'] = df['日期'].dt.month
df['星期'] = df['日期'].dt.weekday + 1  
category_sales = df.groupby('分类名称')['销量(千克)'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
category_sales.plot(kind='bar', color='skyblue')
plt.title('各品类蔬菜总销售量分布', fontsize=15)
plt.xlabel('蔬菜品类', fontsize=12)
plt.ylabel('总销售量(千克)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
print("品类销售分布数据:")
print(category_sales) 
print("各品类销售百分比：")
print((category_sales / category_sales.sum() * 100).round(2).to_string())
quarterly_sales = df.groupby([pd.cut(df['月'], bins=[0,3,6,9,12], labels=['Q1','Q2','Q3','Q4']), 
                      '分类名称'])['销量(千克)'].sum().unstack()
quarterly_percentage = quarterly_sales.div(quarterly_sales.sum(axis=1), axis=0) * 100
plt.figure(figsize=(14, 8))
for column in quarterly_sales.columns[:8]: 
    plt.plot(quarterly_sales.index, quarterly_sales[column], label=column, marker='o', linewidth=2)
plt.title('主要品类季度销售趋势', fontsize=15)
plt.xlabel('季度', fontsize=12)
plt.ylabel('销售量(千克)', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
monthly_category = df.groupby(['月', '分类名称'])['销量(千克)'].sum().unstack()
plt.figure(figsize=(14, 8))
for column in monthly_category.columns[:10]:
    plt.plot(monthly_category.index, monthly_category[column], label=column, marker='o')
plt.title('各品类蔬菜月度销售趋势', fontsize=15)
plt.xlabel('月份', fontsize=12)
plt.ylabel('销售量(千克)', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
item_sales = df.groupby('单品名称')['销量(千克)'].sum().sort_values(ascending=False)
plt.figure(figsize=(14, 6))
item_sales.head(20).plot(kind='bar', color='lightgreen')
plt.title('单品销售量TOP20', fontsize=15)
plt.xlabel('单品名称', fontsize=12)
plt.ylabel('总销售量(千克)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
cumulative = item_sales.cumsum()/item_sales.sum()*100
cumulative.head(20).plot(secondary_y=True, color='r', marker='o')
plt.ylabel('累计百分比(%)', fontsize=12)
plt.tight_layout()
plt.show()
print(cumulative.head(20))
top_20_items = item_sales.head(20).sum() / item_sales.sum() * 100
gini = (len(item_sales)+1-2*(item_sales.cumsum()/item_sales.sum()).sum())/len(item_sales)
print(f"前20单品占总销售量的{top_20_items:.1f}%")
category_daily = df.groupby(['日期', '分类名称'])['销量(千克)'].sum().unstack().fillna(0)
corr_matrix = category_daily.corr()
plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
            center=0, vmin=-1, vmax=1, fmt='.2f')
plt.title('各品类销售量相关系数矩阵', fontsize=15)
plt.tight_layout()
plt.show()
strong_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        corr = corr_matrix.iloc[i, j]
        if abs(corr) > 0.6: 
            strong_pairs.append({
                '品类A': corr_matrix.columns[i],
                '品类B': corr_matrix.columns[j],
                '相关系数': corr
            })
strong_pairs_df = pd.DataFrame(strong_pairs).sort_values('相关系数', ascending=False)
print("强相关品类对:")
print(strong_pairs_df.to_string(index=False))


def bootstrap_correlation(data, n_iterations=1000):
    corr_values = []
    n = len(data)
    for _ in range(n_iterations):
        sample_indices = np.random.choice(n, size=n, replace=True)
        sample = data.iloc[sample_indices]
        corr = sample.corr().values
        corr_values.append(corr)
    corr_values = np.array(corr_values)
    lower = np.percentile(corr_values, 2.5, axis=0)
    upper = np.percentile(corr_values, 97.5, axis=0)
    return lower, upper
lower, upper = bootstrap_correlation(category_daily)
print("\n相关系数95%置信区间:")
for i, col in enumerate(corr_matrix.columns):
    for j in range(i+1, len(corr_matrix.columns)):
        print(f"{col} vs {corr_matrix.columns[j]}: [{lower[i,j]:.3f}, {upper[i,j]:.3f}]")
def outlier_impact_analysis(data, threshold=0.05):
    original_corr = data.corr()
    trimmed_data = data.copy()
    for col in data.columns:
        q_low = data[col].quantile(threshold)
        q_high = data[col].quantile(1-threshold)
        trimmed_data[col] = data[col].clip(q_low, q_high)
    trimmed_corr = trimmed_data.corr()
    impact = (trimmed_corr - original_corr).abs().mean().mean()
    return impact, trimmed_corr
impact_score, trimmed_corr = outlier_impact_analysis(category_daily)
print(f"\n异常值影响评估：相关系数平均变化 {impact_score:.4f}")