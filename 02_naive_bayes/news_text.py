"""第 2 页 · 20 Newsgroups 文本分类。"""
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def nb_news():
    news = fetch_20newsgroups(subset='all')
    X, y = news.data, news.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 词表和 IDF 只从训练文本学习
    transfer = TfidfVectorizer()
    X_train = transfer.fit_transform(X_train)
    X_test = transfer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print('预测类别', y_pred)
    print('准确率', model.score(X_test, y_test))


if __name__ == '__main__':
    nb_news()
