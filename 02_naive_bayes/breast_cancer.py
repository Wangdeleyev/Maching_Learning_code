"""第 2 页 · 高斯朴素贝叶斯与五折分层交叉验证。"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

data = load_breast_cancer()
X, y = data.data, data.target

model = GaussianNB()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

print(f'准确率均值 {scores.mean():.4f}')
print(f'准确率标准差 {scores.std():.4f}')
