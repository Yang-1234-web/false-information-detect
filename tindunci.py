import pandas as pd
import numpy as np
import jieba
import os
import csv
import jieba.analyse
from sklearn.utils import shuffle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder


# 读取训练数据
train_data = pd.read_csv(r'D:\BaiduNetdiskDownload\train+testa\train.csv')
train_df = train_data.dropna()
train_df = shuffle(train_df)

print(f"训练集大小: {len(train_df)}")

punc1 = r'~`!#$%^&*()_+-=|\';":/.,?><~·！@#￥%……&*（）——+-=“：’；、。，？》《{}'


def stop_words_list(filep):
    stop_words = [line.strip() for line in open(filep, 'r', encoding='utf-8').readlines()]
    return stop_words


stopwords = stop_words_list(r'data/stop_words1.txt')


def cleaning(text):
    cutwords = list(jieba.__lcut(text))
    final_cutworms = ''
    for word in cutwords:
        if word not in stopwords and word not in punc1:
            final_cutworms += word + ' '
    return final_cutworms


# 训练数据处理
t = pd.DataFrame(train_df.astype(str))
train_df["text"] = t["text"].apply(cleaning)
X = train_df['text']  # 特征：清洗后的文本
y = train_df['label']  # 标签：待预测的类别

# 编码标签（如果是字符串标签）
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
    joblib.dump(le, 'label_encoder.pkl')

# 按8:2划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

## TFIDF - 针对小数据集调整参数
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,  # 减少特征数量，防止过拟合
    min_df=2,  # 提高最小文档频率
    max_df=0.8,  # 增加最大文档频率
    ngram_range=(1, 2),  # 减少到2-gram
    sublinear_tf=True,  # 使用子线性TF缩放
    smooth_idf=True,  # 平滑IDF
    norm='l2'  # L2归一化
)

# 训练集：学习词汇表并转换为TF-IDF矩阵
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
# 测试集：用训练集的词汇表转换
X_test_tfidf = tfidf_vectorizer.transform(X_test)
print(f"训练集特征维度: {X_train_tfidf.shape}")
print(f"测试集特征维度: {X_test_tfidf.shape}")

# 处理类别不平衡（如果存在）
from collections import Counter

print(f"训练集类别分布: {Counter(y_train)}")

## 模型训练 - 针对小数据集调整参数
lr_model = LogisticRegression(
    random_state=42,  # 固定随机种子
    max_iter=2000,  # 增加迭代次数确保收敛
    multi_class='multinomial',  # 多分类模式
    solver='lbfgs',  # 优化器（适合多分类）
    C=0.5,  # 增加正则化强度（防止过拟合）
    class_weight='balanced'  # 处理类别不平衡
)
lr_model.fit(X_train_tfidf, y_train)  # 用训练集拟合模型
y_pred = lr_model.predict(X_test_tfidf)  # 测试集预测标签
y_pred_proba = lr_model.predict_proba(X_test_tfidf)  # 预测每个类别的概率

print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")  # 整体准确率
print(classification_report(y_test, y_pred))  # 详细指标

# 保存模型和TF-IDF向量器
joblib.dump(lr_model, 'logistic_regression_model.pkl')
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')


# ==================== 处理测试集并输出结果 ====================

def process_test_data_and_predict(test_csv_path, output_csv_path):
    """
    处理测试集数据并输出预测结果

    参数:
    test_csv_path: 测试集CSV文件路径
    output_csv_path: 输出结果CSV文件路径
    """
    # 加载测试数据
    test_data = pd.read_csv(test_csv_path)
    print(f"测试集数据量: {len(test_data)}")

    # 确保测试集有id列
    if 'id' not in test_data.columns:
        # 如果没有id列，创建从0开始的id
        test_data['id'] = range(len(test_data))
        print("警告: 测试集没有id列，已自动创建")

    # 文本清洗
    test_data_cleaned = test_data.copy()
    test_data_cleaned["cleaned_text"] = test_data_cleaned["text"].astype(str).apply(cleaning)

    # 加载模型和向量器
    model = joblib.load('logistic_regression_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')

    # 转换为TF-IDF特征
    X_test_tfidf = vectorizer.transform(test_data_cleaned["cleaned_text"])

    # 预测概率
    probabilities = model.predict_proba(X_test_tfidf)

    # 获取label=1的概率（假设是二分类问题，label=1在第二列）
    # 如果是多分类问题，需要确认哪个类别对应label=1
    if probabilities.shape[1] > 1:
        prob_label_1 = probabilities[:, 1]  # 取label=1的概率
    else:
        prob_label_1 = probabilities[:, 0]  # 如果只有一列

    # 创建结果DataFrame - 只包含id和prob
    results_df = pd.DataFrame({
        'id': test_data_cleaned['id'],
        'prob': prob_label_1
    })

    # 保存结果到CSV
    results_df.to_csv(output_csv_path, index=False)
    print(f"预测结果已保存到: {output_csv_path}")
    print(f"结果文件包含 {len(results_df)} 条记录")

    return results_df



test_csv_path = 'data/Atest.csv' # 修改为你的测试集路径
output_csv_path = 'test_predictions1.csv'
try:
     results = process_test_data_and_predict(test_csv_path, output_csv_path)
     print("\n前5条预测结果:")
     print(results.head())
except Exception as e:
     print(f"处理测试集时出错: {e}")
     print("请检查测试集文件路径和格式")


# ==================== 原有函数保持不变 ====================

def predict_text(text, model, vectorizer):
    cleaned_text = cleaning(text)  # 清洗新文本
    text_tfidf = vectorizer.transform([cleaned_text])  # 转换为TF-IDF特征
    prediction = model.predict(text_tfidf)[0]  # 预测类别
    probability = model.predict_proba(text_tfidf)[0]  # 类别概率
    return prediction, probability


def load_model_and_predict(text, model_path, vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return predict_text(text, model, vectorizer)