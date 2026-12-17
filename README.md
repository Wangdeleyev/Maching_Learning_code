# 机器学习代码汇总

按原讲义的 8 个章节整理了 18 个 Python 文件。表格中的页码对应原 PDF，点击示例名可直接阅读代码。

## 开始运行

建议使用 Python 3.10–3.12。在项目根目录安装依赖，先运行一个自带数据的例子。

```shell
python -m pip install -r requirements.txt
python 02_naive_bayes/breast_cancer.py
```

预期五折准确率的均值为 `0.9385`，标准差为 `0.0235`。带图的例子会打开 Matplotlib 窗口，关闭图窗后脚本继续执行。

约会、病马和 SECOM 示例需要先按[数据准备说明](data/README.md)放好文件。20 Newsgroups、人脸和房价示例在首次运行时由 scikit-learn 下载数据。只有病马 XGBoost 示例用到 xgboost。

## 按页查找

| 章节 | 页码 | Python 示例 | 运行内容 |
|---|---|---|---|
| 01 KNN | 1 | [手写 KNN](01_knn/knn_manual.py) | 欧氏距离、排序和多数投票 |
| 01 KNN | 1 | [约会对象分类](01_knn/knn_dating.py) | 标准化和 KNeighborsClassifier |
| 02 朴素贝叶斯 | 2 | [乳腺癌分类](02_naive_bayes/breast_cancer.py) | GaussianNB 与五折分层交叉验证 |
| 02 朴素贝叶斯 | 2 | [新闻文本分类](02_naive_bayes/news_text.py) | TF-IDF 和 MultinomialNB |
| 03 决策树 | 2 | [葡萄酒分类](03_decision_tree/wine_tree.py) | 训练决策树并计算测试准确率 |
| 04 支持向量机 | 3 | [手写数字分类](04_svm/digits_grid_search.py) | 在 Pipeline 中使用 GridSearchCV |
| 05 聚类 | 4 | [平均人脸](05_clustering/olivetti_faces.py) | 40 个聚类中心、重建图和均方误差 |
| 05 聚类 | 5 | [半月形数据](05_clustering/moons.py) | 对比 K-means、单链接层次聚类和 DBSCAN |
| 06 线性模型 | 6 | [线性回归](06_linear_models/linear_regression.py) | 拟合、预测和回归直线 |
| 06 线性模型 | 7 | [Lasso](06_linear_models/lasso.py) | 筛选非零系数并与普通线性回归比较 |
| 06 线性模型 | 7 | [岭回归](06_linear_models/california_ridge.py) | 加利福尼亚房价预测 |
| 06 线性模型 | 8 | [病马逻辑回归](06_linear_models/horse_logistic_roc.py) | 独立执行预处理、分类和 ROC 绘图 |
| 07 PCA | 9 | [SVD 实现 PCA](07_pca/svd_pca.py) | 投影、累计贡献率及测试集变换 |
| 07 PCA | 9–10 | [SECOM 降维](07_pca/secom_pca.py) | 均值填补、方差曲线、五折选择主成分数 |
| 08 集成学习 | 11 | [病马公共预处理](08_ensemble/horse_preprocessing.py) | 单独运行可检查形状和标签分布 |
| 08 集成学习 | 11 | [逻辑回归基线](08_ensemble/horse_logistic.py) | 分类报告、AUC 和混淆矩阵 |
| 08 集成学习 | 12 | [AdaBoost](08_ensemble/horse_adaboost.py) | 对比提升模型 |
| 08 集成学习 | 12 | [XGBoost](08_ensemble/horse_xgboost.py) | 对比梯度提升树 |

第 8 章的三个模型会自动调用同目录的 `horse_preprocessing.py`。直接运行所需模型即可，无须提前执行公共文件。原始第 23 列为结局，存活记为 0，死亡与安乐死记为 1。缺失结局不参与训练或评分。

## 整理说明

- 按完整示例合并分段截图，包括第 5 页的绘图和第 9–10 页的交叉验证。第 4 页展示了整脸聚类代码，单张图像灰度量化只出现在题干中。
- 修正手写 KNN 的一维切片、计数器名称，以及文本分类中的导入、拼写和入口判断。手写 KNN 和 SVD 函数均附带小型运行示例。
- 保留第 8 页的独立逻辑回归版本，以及第 11 页使用公共预处理的版本。第 8 章三个分类器使用同一套预处理。
- 将本机路径改成项目相对路径，给决策树指定随机种子。运行结果可能随依赖版本略有变化。
