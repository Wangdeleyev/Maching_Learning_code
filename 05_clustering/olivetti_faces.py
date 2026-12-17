"""第 4 页 · 把每张 64×64 的人脸当作一个样本。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_olivetti_faces

folder = Path(__file__).resolve().parents[1] / 'data' / 'sklearn'
faces = fetch_olivetti_faces(data_home=folder)
X = faces.data
print('样本矩阵', X.shape)
print('原始图像', faces.images.shape)

model = KMeans(n_clusters=40, random_state=42, n_init=10)
model.fit(X)
centers = model.cluster_centers_
labels = model.labels_

# 用样本所属簇的平均人脸进行重建
X_new = centers[labels]
mse = np.mean((X - X_new) ** 2)
print('MSE', mse)

# 上排为原图，下排为重建图，使用相同的灰度范围
fig, ax = plt.subplots(2, 6, figsize=(12, 4))
for i in range(6):
    j = i * 10
    ax[0, i].imshow(X[j].reshape(64, 64), cmap='gray', vmin=0, vmax=1)
    ax[1, i].imshow(X_new[j].reshape(64, 64), cmap='gray', vmin=0, vmax=1)
    ax[0, i].axis('off')
    ax[1, i].axis('off')

plt.tight_layout()
plt.show()
