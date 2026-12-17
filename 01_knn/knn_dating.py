"""第 1 页 · 用 sklearn 根据三项约会特征分类。"""
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 前三列为特征，第 4 列为类别编号
folder = Path(__file__).resolve().parents[1] / 'data'
data = np.loadtxt(folder / 'datingTestSet2.txt', delimiter='\t')
X, y = data[:, :3], data[:, 3].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 使用训练集的均值和标准差处理两部分数据
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_s, y_train)
y_pred = knn.predict(X_test_s)
print('Accuracy', accuracy_score(y_test, y_pred))
