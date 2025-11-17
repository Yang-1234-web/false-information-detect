import pandas as pd
import numpy as np
import jieba
import joblib
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------
# 1. 定义与训练一致的预处理函数（必须与训练时保持一致）
# ----------------------
# 标点符号集合（与训练时相同）
punc1 = r'~`!#$%^&*()_+-=|\';":/.,?><~·！@#￥%……&*（）——+-=“：’；、。，？》《{}'

# 加载停用词（需与训练时使用相同的停用词表）
def stop_words_list(filep):
    stop_words = [line.strip() for line in open(filep, 'r', encoding='utf-8').readlines()]
    return stop_words

# 文本清洗函数（分词、去停用词、去标点）
def cleaning(text):
    # 确保输入为字符串（避免非字符串类型报错）
    text = str(text) if text is not None else ''
    cutwords = list(jieba.lcut(text))  # 与训练时一致的分词方式
    final_cutworms = ''
    for word in cutwords:
        if word not in stopwords and word not in punc1:
            final_cutworms += word + ' '
    return final_cutworms

# ----------------------
# 2. 加载训练好的模型和向量器
# ----------------------
def load_models(model_path='logistic_regression_model.pkl', vectorizer_path='tfidf_vectorizer.pkl'):
    """加载保存的模型和TF-IDF向量器"""
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("模型和向量器加载成功！")
        return model, vectorizer
    except Exception as e:
        print(f"加载模型失败：{e}")
        return None, None

# ----------------------
# 3. 单个文本预测函数
# ----------------------
def predict_single_text(text, model, vectorizer, stopwords):
    """对单个文本进行预测"""
    cleaned_text = cleaning(text)  # 用训练时的清洗逻辑处理
    text_tfidf = vectorizer.transform([cleaned_text])  # 转换为TF-IDF特征（使用训练好的向量器）
    prediction = model.predict(text_tfidf)[0]  # 预测类别
    probability = model.predict_proba(text_tfidf)[0]  # 类别概率分布
    return {
        "text": text,
        "cleaned_text": cleaned_text,
        "predicted_label": prediction,
        "probabilities": probability  # 数组形式，顺序与训练时的类别一致
    }

# ----------------------
# 4. 批量测试集评估函数
# ----------------------
def evaluate_test_set(test_data_path, model, vectorizer, stopwords):
    """对测试集进行批量预测并输出评估指标"""
    # 读取测试集
    test_df = pd.read_csv(test_data_path)
    test_df = test_df.dropna()  # 去除空值（与训练时处理一致）
    print(f"测试集规模：{test_df.shape[0]} 条数据")

    # 预处理测试集文本
    test_df["text"] = test_df["text"].astype(str).apply(cleaning)  # 清洗文本
    X_test = test_df['text']
    y_test = test_df['label']  # 测试集真实标签（需确保测试集有label列）

    # 转换为TF-IDF特征（使用训练好的向量器，避免数据泄露）
    X_test_tfidf = vectorizer.transform(X_test)

    # 预测
    y_pred = model.predict(X_test_tfidf)
    y_pred_proba = model.predict_proba(X_test_tfidf)

    # 输出评估指标
    print(f"\n测试集准确率: {accuracy_score(y_test, y_pred):.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))

    # 绘制混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=np.unique(y_test),
                yticklabels=np.unique(y_test))
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.savefig('confusion_matrix_test.png')  # 保存混淆矩阵图片
    print("\n混淆矩阵已保存为 'confusion_matrix_test.png'")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba
    }

stopwords_path = r'data/stop_words1.txt'  # 与训练时相同的停用词表路径
test_data_path = r'D:\BaiduNetdiskDownload\train+testa\testa.csv'  # 测试集文件路径
model_path = 'logistic_regression_model.pkl'  # 模型保存路径
vectorizer_path = 'tfidf_vectorizer.pkl'  # 向量器保存路径

# 加载停用词
stopwords = stop_words_list(stopwords_path)
print(f"已加载停用词表，共 {len(stopwords)} 个停用词")

# 加载模型和向量器
lr_model, tfidf_vectorizer = load_models(model_path, vectorizer_path)
if not lr_model or not tfidf_vectorizer:
     exit(1)  # 加载失败则退出
