"""第 5 页 · 在同一组半月形数据上比较三种聚类算法。"""
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

X, y = make_moons(n_samples=600, noise=0.06, random_state=42)

kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
y1 = kmeans.fit_predict(X)

hc = AgglomerativeClustering(n_clusters=2, linkage='single')
y2 = hc.fit_predict(X)

dbscan = DBSCAN(eps=0.16, min_samples=5)
y3 = dbscan.fit_predict(X)

# ARI 使用全部标签，轮廓系数排除噪声点
names = ['K-means', 'Hierarchical', 'DBSCAN']
labels = [y1, y2, y3]
for name, label in zip(names, labels):
    mask = label != -1
    ari = adjusted_rand_score(y, label)
    sil = silhouette_score(X[mask], label[mask])
    print(f'{name} ARI={ari:.4f}, 轮廓系数={sil:.4f}')

# 按原坐标绘图，噪声点标为黑色叉号
plt.figure(figsize=(12, 8))
titles = ['Original', 'K-means', 'Hierarchical', 'DBSCAN']
results = [y, y1, y2, y3]

for i in range(4):
    plt.subplot(2, 2, i + 1)
    label = results[i]
    mask = label != -1
    plt.scatter(X[mask, 0], X[mask, 1], c=label[mask], cmap='coolwarm', s=15)
    plt.scatter(X[~mask, 0], X[~mask, 1], c='black', marker='x')
    plt.title(titles[i])
    plt.axis('equal')

plt.tight_layout()
plt.show()
