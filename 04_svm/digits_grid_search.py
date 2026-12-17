"""第 3 页 · 手写数字 SVM 分类和五折网格搜索。"""
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC())
    ])

    # 双下划线将步骤名和模型参数名连接起来
    param_grid = {
        'svm__kernel': ['linear', 'rbf', 'poly'],
        'svm__C': [0.1, 1, 10],
        'svm__gamma': ['scale', 0.01, 0.1]
    }

    grid_search = GridSearchCV(
        estimator=pipe, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    y_pred = grid_search.best_estimator_.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print('最佳参数', grid_search.best_params_)
    print('测试准确率', test_acc)


if __name__ == '__main__':
    main()
