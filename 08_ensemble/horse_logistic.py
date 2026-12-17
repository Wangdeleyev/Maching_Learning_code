"""第 11 页 · 用逻辑回归预测病马结局。"""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from horse_preprocessing import load_horse_data

X_train, X_test, y_train, y_test = load_horse_data()

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print('AUC', roc_auc_score(y_test, y_prob))
print('混淆矩阵')
print(confusion_matrix(y_test, y_pred))
