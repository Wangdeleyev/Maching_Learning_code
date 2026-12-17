"""第 12 页 · 用XGBoost预测病马结局。"""
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from horse_preprocessing import load_horse_data

X_train, X_test, y_train, y_test = load_horse_data()

model = XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.1,
    eval_metric='logloss', random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print('AUC', roc_auc_score(y_test, y_prob))
print('混淆矩阵')
print(confusion_matrix(y_test, y_pred))
