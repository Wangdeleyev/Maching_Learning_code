#使用 fetch_california_housing()函数从 sklearn.datasets 模块中加载加利福尼亚房
#价数据集，使用岭回归进行建模，分析不同的模型正则化参数对模型性能的影响。
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression,Lasso,Ridge
from sklearn.model_selection import train_test_split,GridSearchCV
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.metrics import mean_squared_error,r2_score
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
#加载数据
house = fetch_california_housing()
X = house.data
y = house.target 
X_train,X_test,y_train,y_test = train_test_split (X,y,test_size=0.2,random_state= 42)
# 做一个Lasso和岭回归流水线练练手
Ridge_regression = Pipeline([
    ('poly',PolynomialFeatures(include_bias=False,degree=2)),
    ('scaler',StandardScaler()),
    ('ridge',Ridge(alpha=1.0))
])
Lasso_regression = Pipeline([
    ('poly',PolynomialFeatures(degree=2,include_bias=False)),
    ('scaler',StandardScaler()),
    ('lasso',Lasso(alpha=1.0))
])
#做一个实例化
Ridge_regression.fit(X_train, y_train)
y_pred = Ridge_regression.predict(X_test)
print("岭回归MSE", mean_squared_error(y_test, y_pred))
print("岭回归R2", r2_score(y_test, y_pred))
#探究最好的alpha，可以直接写循环，这里我采用网格搜索
parameter_grid = {
    'ridge__alpha': [0.01, 1, 100]
}
grid_search = GridSearchCV(
    estimator= Ridge_regression,
    param_grid= parameter_grid,
    cv = 5,
    scoring='r2',
    return_train_score = True,
)

#重新训练
grid_search.fit(X_train,y_train)
print("最优参数：", grid_search.best_params_)
print("最优交叉验证R²：", grid_search.best_score_)
print("测试集R²：", grid_search.score(X_test, y_test))
"""可视化部分"""
results = grid_search.cv_results_
alphas = parameter_grid['ridge__alpha']
train_scores = results['mean_train_score']
test_score = results['mean_test_score']
plt.semilogx(alphas, train_scores, label = 'trainR2')
plt.semilogx(alphas, test_score , label = 'Validation R2')
plt.xlabel('Alpha')
plt.ylabel('R²')
plt.legend()
plt.grid()
plt.show()
"""岭回归曲线"""
best_model = grid_search.best_estimator_
x = np.linspace(X_test[:,0].min(), X_test[:,0].max(), 100)
X_plot = np.tile(np.median(X_train, axis=0), (100, 1))
X_plot[:,0] = x
y_plot = best_model.predict(X_plot)
plt.scatter(X_test[:,0], y_test, s=5, alpha=0.3, label='Actual')
plt.plot(x, y_plot, color='red', label='Ridge')
plt.xlabel('Median Income')
plt.ylabel('House Price')
plt.legend()
plt.show()