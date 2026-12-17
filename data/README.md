# 数据准备

从 GitHub 克隆项目后，按需下载准备运行的示例所使用的数据。将下表中的文件直接放到本目录。脚本会按自身所在位置找文件，可以从任意工作目录启动。

| 示例 | 原始数据 | 本目录中需要的文件 |
|---|---|---|
| sklearn KNN | [Machine Learning in Action 第 2 章](https://github.com/pbharrin/machinelearninginaction/blob/master/Ch02/datingTestSet2.txt) | `datingTestSet2.txt`，最后一列使用数字标签 |
| 病马分类与集成学习 | [UCI Horse Colic](https://archive.ics.uci.edu/dataset/47/horse+colic) · [下载 ZIP](https://archive.ics.uci.edu/static/public/47/horse+colic.zip) | 解压出 `horse-colic.data` 和 `horse-colic.test` |
| 工业数据降维 | [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) · [下载 ZIP](https://archive.ics.uci.edu/static/public/179/secom.zip) | 解压出 `secom.data` 和 `secom_labels.data` |

20 Newsgroups 首次运行自动下载到 sklearn 默认缓存。Olivetti Faces、California Housing 由 sklearn 下载到本目录的 `sklearn/` 子目录。其余示例使用内置数据或代码生成的数据。

本目录的数据和下载缓存默认由 Git 忽略。请保留此处的说明文件。
