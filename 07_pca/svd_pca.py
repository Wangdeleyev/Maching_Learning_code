"""第 9 页 · 用 NumPy 的紧凑 SVD 实现 PCA。"""
import numpy as np


def fit_pca(X, k):
    # 按列中心化
    mean = np.mean(X, axis=0)
    Xc = X - mean
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)

    # Vt 的前 k 行转置后，每列对应一个主成分方向
    W = Vt[:k, :].T
    Z = Xc @ W
    ratio = np.sum(s[:k] ** 2) / np.sum(s ** 2)
    return mean, W, Z, ratio


if __name__ == '__main__':
    # 最小运行示例，测试集使用训练集的均值和投影矩阵
    X = np.array([[1, 2], [2, 1], [4, 5], [5, 4]], dtype=float)
    X_test = np.array([[3, 4]], dtype=float)
    mean, W, Z, ratio = fit_pca(X, k=1)
    print('降维后的训练集', Z)
    print('累计方差贡献率', ratio)
    print('降维后的测试集', (X_test - mean) @ W)
