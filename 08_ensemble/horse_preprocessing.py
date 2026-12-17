"""第 11 页 · 供三个病马分类模型共用的预处理。"""
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_horse_data():
    folder = Path(__file__).resolve().parents[1] / 'data'
    train = np.genfromtxt(folder / 'horse-colic.data', missing_values='?')
    test = np.genfromtxt(folder / 'horse-colic.test', missing_values='?')

    # 删除标签缺失的样本。死亡或安乐死为 1，存活为 0
    train = train[~np.isnan(train[:, 22])]
    test = test[~np.isnan(test[:, 22])]
    y_train = (train[:, 22] != 1).astype(int)
    y_test = (test[:, 22] != 1).astype(int)

    # 前 22 列中排除病例编号，列号从 0 开始
    num = [3, 4, 5, 15, 18, 19, 21]
    cat = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20]

    # 中位数受极端读数影响较小
    imputer = SimpleImputer(strategy='median')
    A_train = imputer.fit_transform(train[:, num])
    A_test = imputer.transform(test[:, num])

    scaler = StandardScaler()
    A_train = scaler.fit_transform(A_train)
    A_test = scaler.transform(A_test)

    # 用实际出现过的众数填补类别，再做独热编码
    imputer = SimpleImputer(strategy='most_frequent')
    B_train = imputer.fit_transform(train[:, cat])
    B_test = imputer.transform(test[:, cat])

    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    B_train = encoder.fit_transform(B_train)
    B_test = encoder.transform(B_test)

    X_train = np.hstack((A_train, B_train))
    X_test = np.hstack((A_test, B_test))
    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_horse_data()
    print('训练集和测试集', X_train.shape, X_test.shape)
    print('训练集存活和未存活数量', np.bincount(y_train))
    print('测试集存活和未存活数量', np.bincount(y_test))
