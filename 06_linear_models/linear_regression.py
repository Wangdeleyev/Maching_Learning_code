"""第 6 页 · 一元线性回归、预测和拟合直线。"""
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

X, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print('斜率', model.coef_[0])
print('截距', model.intercept_)
print('R2 得分', r2_score(y_test, y_pred))
print('预测结果', model.predict([[1.5]]))

plt.scatter(X_train, y_train, color='blue', label='Train')
plt.scatter(X_test, y_test, color='orange', label='Test')
X_line = [[X.min()], [X.max()]]
plt.plot(X_line, model.predict(X_line), color='red', label='Regression')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()
