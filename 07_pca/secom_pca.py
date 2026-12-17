"""第 9–10 页 · SECOM 累计方差贡献率与五折分类评估。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parents[1] / 'data'
X = np.loadtxt(folder / 'secom.data')
y = np.loadtxt(folder / 'secom_labels.data', usecols=0)

# 全部样本用于画方差曲线和最后输出降维坐标
mean = np.nanmean(X, axis=0)
X_fill = np.where(np.isnan(X), mean, X)
scaler = StandardScaler()
X_std = scaler.fit_transform(X_fill)
pca = PCA()
X_pca = pca.fit_transform(X_std)
ratio = np.cumsum(pca.explained_variance_ratio_)

plt.plot(range(1, len(ratio) + 1), ratio)
plt.xlabel('k')
plt.ylabel('Cumulative explained variance')
plt.grid()
plt.show()

# 每折重新学习填补均值、标准化参数和主成分方向
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
k_list = [5, 10, 12, 20, 50, 100, 134, 170, 200]
scores = np.zeros(len(k_list))

for train, test in cv.split(X, y):
    X_train, X_test = X[train], X[test]
    y_train, y_test = y[train], y[test]

    mean = np.nanmean(X_train, axis=0)
    X_train = np.where(np.isnan(X_train), mean, X_train)
    X_test = np.where(np.isnan(X_test), mean, X_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    pca = PCA()
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    for i, k in enumerate(k_list):
        model = LogisticRegression(class_weight='balanced', max_iter=2000)
        model.fit(X_train[:, :k], y_train)
        y_pred = model.predict(X_test[:, :k])
        scores[i] += balanced_accuracy_score(y_test, y_pred)

scores = scores / 5
for i, k in enumerate(k_list):
    print(f'k={k}, 累计贡献率={ratio[k - 1]:.4f}, 平衡准确率={scores[i]:.4f}')

best_k = k_list[np.argmax(scores)]
X_new = X_pca[:, :best_k]
print('最佳 k', best_k)
print('降维前', X.shape)
print('降维后', X_new.shape)
