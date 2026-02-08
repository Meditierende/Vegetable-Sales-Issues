import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
try:
    df = pd.read_excel(r"C:\Users\陈瑜倩\Desktop\C题\合并数据.xlsx")
    print(f"数据加载成功，共{len(df)}条记录")
except Exception as e:
    print("数据加载失败:", e)
    exit()
item_features = df.groupby('单品名称').agg({
    '销量(千克)': ['sum', 'mean', 'std', 'count'], 
    '销售单价(元/千克)': ['mean', 'std'],         
    '是否打折销售': lambda x: (x == '是').mean()  
}).fillna(0)
item_features.columns = [
    '总销量', '平均销量', '销量标准差', '销售天数',
    '平均价格', '价格标准差', '打折频率'
]
item_features['销量稳定性'] = item_features['平均销量'] / (item_features['销量标准差'] + 1e-6)
item_features['价格稳定性'] = item_features['平均价格'] / (item_features['价格标准差'] + 1e-6)
item_features = item_features[item_features['销售天数'] >= 10]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(item_features)
sse = []
k_range = range(2, 10)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_features)
    sse.append(kmeans.inertia_)
plt.figure(figsize=(10, 6))
plt.plot(k_range, sse, 'bo-')
plt.xlabel('聚类数量 (k)')
plt.ylabel('SSE (簇内平方和)')
plt.title('肘部法则确定最佳聚类数量')
plt.xticks(k_range)
plt.grid(True)
plt.tight_layout()
plt.show()
silhouette_scores = []
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(scaled_features)
    silhouette_scores.append(silhouette_score(scaled_features, labels))
plt.figure(figsize=(10, 6))
plt.plot(k_range, silhouette_scores, 'bo-')
plt.xlabel('聚类数量 (k)')
plt.ylabel('轮廓系数')
plt.title('不同聚类数量的轮廓系数')
plt.xticks(k_range)
plt.grid(True)
plt.tight_layout()
plt.show()
best_k = k_range[np.argmax(silhouette_scores)]
print(f"建议的聚类数量: {best_k}")
kmeans = KMeans(n_clusters=best_k, random_state=42)
clusters = kmeans.fit_predict(scaled_features)
item_features['聚类'] = clusters
cluster_summary = item_features.groupby('聚类').mean()
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_features)
plt.figure(figsize=(12, 8))
sns.scatterplot(
    x=pca_result[:, 0], 
    y=pca_result[:, 1], 
    hue=clusters, 
    palette='viridis',
    s=100,
    alpha=0.7
)
plt.title('单品聚类结果(PCA降维可视化)')
plt.xlabel('PCA主成分1')
plt.ylabel('PCA主成分2')
plt.legend(title='聚类')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
for cluster_id in range(best_k):
    cluster_items = item_features[item_features['聚类'] == cluster_id]
    top_items = cluster_items.sort_values('总销量', ascending=False)
    print(f"\n聚类{cluster_id} - 单品(按总销量排序):")
    print(top_items[['总销量', '平均销量', '平均价格', '打折频率']].to_string())

print("\n=== 聚类质量指标 ===")
print(f"轮廓系数: {silhouette_score(scaled_features, clusters):.3f}")
print(f"Calinski-Harabasz指数: {calinski_harabasz_score(scaled_features, clusters):.1f}")
print(f"Davies-Bouldin指数: {davies_bouldin_score(scaled_features, clusters):.3f}")