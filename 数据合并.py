import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

df_item = pd.read_excel(r'C:\Users\陈瑜倩\Desktop\C题\附件1.xlsx') 
df_sales = pd.read_excel(r'C:\Users\陈瑜倩\Desktop\C题\附件2.xlsx') 
df_price = pd.read_excel(r'C:\Users\陈瑜倩\Desktop\C题\附件3.xlsx') 
df_sales = df_sales.rename(columns={'销售日期': '日期'})
for df in [df_item, df_sales, df_price]:
    df['单品编码'] = df['单品编码'].astype(str)
df = pd.merge(df_sales, df_item, on='单品编码', how='left')
df = pd.merge(df, df_price, on=['日期', '单品编码'], how='left')
print("合并后的数据列名:", df.columns.tolist())
print("\n前5行数据示例:")
print(df.head())
print("\n各列缺失值统计:")
print(df.isnull().sum())
df.to_excel(r'C:\Users\陈瑜倩\Desktop\C题\合并数据.xlsx', index=False)