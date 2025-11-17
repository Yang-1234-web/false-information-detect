import numpy as np
import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 加载训练数据
train_df = pd.read_csv(r'D:\BaiduNetdiskDownload\train+testa\train.csv')
train_df = train_df.dropna()
train_df = shuffle(train_df, random_state=42)

print(f"数据分布:\n{train_df['label'].value_counts()}")

# 定义文本清洗函数
punc = r'~`!#$%^&*()_+-=|\';":/.,?><~·！@#￥%……&*（）——+-="：’；、。，？》《{}'

def stop_words_list(filepath):
    try:
        stop_words = [line.strip() for line in open(filepath, 'r', encoding='utf-8').readlines()]
        return stop_words
    except:
        print("停用词文件未找到，使用空停用词列表")
        return []

stopwords = stop_words_list(r'data/stop_words1.txt')

def cleaning(text):
    text = str(text)
    cutwords = list(jieba.__lcut_for_search(text))
    final_cutwords = []
    for word in cutwords:
        word = word.strip()
        if (word and
            word not in stopwords and
            word not in punc and
            len(word) > 1):
            final_cutwords.append(word)
    return ' '.join(final_cutwords)

# 数据预处理
train_df["Report Content"] = train_df["Report Content"].apply(lambda x: x.split("##") if isinstance(x, str) else [])
t = pd.DataFrame(train_df.astype(str))
train_df["data"] = t["Ofiicial Account Name"] + " " + t["Title"] + " " + t["Report Content"]
train_df["cleaned_data"] = train_df["data"].apply(cleaning)

# 移除空文本
train_df = train_df[train_df['cleaned_data'].str.len() > 0]

# 准备训练数据
X = train_df["cleaned_data"]
y = np.asarray(train_df["label"])

# 数据分割
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"训练集大小: {len(X_train)}")
print(f"验证集大小: {len(X_val)}")

# 特征提取方法
def tfidf_features(x_train, x_test, max_features=5000):
    transfer = TfidfVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    x_train_tfidf = transfer.fit_transform(x_train)
    x_test_tfidf = transfer.transform(x_test)
    return x_train_tfidf, x_test_tfidf, transfer

def countvec_features(x_train, x_test, max_features=5000):
    transfer = CountVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2),
        stop_words=stopwords
    )
    x_train_count = transfer.fit_transform(x_train)
    x_test_count = transfer.transform(x_test)
    return x_train_count, x_test_count, transfer

# 选择特征提取方法
print("正在提取TF-IDF特征...")
X_train_feat, X_val_feat, vectorizer = tfidf_features(X_train, X_val)

# 或者使用CountVectorizer
# print("正在提取CountVectorizer特征...")
# X_train_feat, X_val_feat, vectorizer = countvec_features(X_train, X_val)

print(f"特征维度: {X_train_feat.shape}")

# 创建并训练SVM模型
svm_model = SVC(
    kernel='linear',  # 线性核函数，适合文本分类
    C=1.0,           # 正则化参数
    class_weight='balanced',  # 处理类别不平衡
    probability=True, # 启用概率预测
    random_state=42
)

print("训练SVM模型...")
svm_model.fit(X_train_feat, y_train)

# 在验证集上评估
y_val_pred = svm_model.predict(X_val_feat)
val_accuracy = accuracy_score(y_val, y_val_pred)
print(f"验证集准确率: {val_accuracy:.4f}")

print("\n详细分类报告:")
print(classification_report(y_val, y_val_pred))

# 保存模型和向量器
joblib.dump(svm_model, 'svm_model.pkl')
joblib.dump(vectorizer, 'feature_vectorizer.pkl')
print("模型已保存")

# 加载测试数据并进行预测
test_df = pd.read_csv("rdata/Atest.csv", encoding='utf-8')

# 测试集预处理
print("正在清洗文本...")
train_df["cleaned_text"] = train_df["text"].apply(cleaning)

# 使用保存的向量器转换测试数据
X_test_feat = vectorizer.transform(test_df["cleaned_text5555"])

# 预测
test_pred_proba = svm_model.predict_proba(X_test_feat)[:, 1]  # 获取正类概率
test_pred = svm_model.predict(X_test_feat)  # 获取类别预测

# 创建提交文件
submission = pd.DataFrame({
    'id': test_df['id'],
    'label': test_pred,
    'prob': test_pred_proba  # 可选：同时保存概率值
})

# 保存结果
submission[['id', 'label']].to_csv('submit_SVM_tfidf.csv', index=False)
print("预测结果已保存到 submit_SVM_tfidf.csv")

# 显示预测结果分布
print(f"\n预测结果分布:\n{submission['label'].value_counts()}")