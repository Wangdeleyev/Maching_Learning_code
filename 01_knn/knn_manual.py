"""第 1 页 · NumPy 手写 K 近邻分类器。"""
from collections import Counter

import numpy as np


class KNNClassifier:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.array(X, dtype=float)
        self.y_train = np.array(y)

    def predict(self, X_test):
        X_test = np.array(X_test, dtype=float)
        predictions = []

        for x in X_test:
            # 对每个训练样本，沿特征维度计算欧氏距离
            diff = x - self.X_train
            squared_diff = diff ** 2
            sum_squared = np.sum(squared_diff, axis=1)
            distances = np.sqrt(sum_squared)

            # 取距离最小的 k 个训练样本
            sorted_indices = np.argsort(distances)
            k_indices = sorted_indices[:self.k]
            k_nearest_labels = self.y_train[k_indices]

            # 多数投票
            label_counts = Counter(k_nearest_labels)
            most_common = label_counts.most_common(1)
            most_common_label = most_common[0][0]
            predictions.append(most_common_label)

        return np.array(predictions)


if __name__ == '__main__':
    # 最小运行示例
    model = KNNClassifier(k=3)
    model.fit([[0, 0], [1, 0], [0, 1], [5, 5], [5, 6], [6, 5]], [0, 0, 0, 1, 1, 1])
    print('预测类别', model.predict([[0, 0.5], [5.5, 5]]))
