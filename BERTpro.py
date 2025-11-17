# =========================
# bert_fake_news_frozen.py
# =========================
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.utils import shuffle
import jieba
from tqdm import tqdm
import torch.nn.functional as f

# ========== 数据与停用词清理 ==========
punc1 = r'~`!#$%^&*()_+-=|\';":/.,?><~·！@#￥%……&*（）——+-=“：’；、。，？》《{}'

def stop_words_list(filep):
    stop_words = [line.strip() for line in open(filep, 'r', encoding='utf-8').readlines()]
    return stop_words

stopwords = stop_words_list(r'data/stop_words1.txt')

def cleaning(text):
    cutwords = list(jieba.__lcut(text))  # ✅ 修正为正确分词接口
    final_cutwords = ''
    for word in cutwords:
        if word not in stopwords and word not in punc1:
            final_cutwords += word + ' '
    return final_cutwords

# ========== 加载训练集 ==========
train_df = pd.read_csv(r'D:\BaiduNetdiskDownload\train+testa\train.csv')
train_df = shuffle(train_df, random_state=42)
train_df = train_df.astype(str)
train_df["text"] = train_df["text"].apply(cleaning)

# ========== 数据集类 ==========
class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ========== 初始化模型 ==========
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
model = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)

# 冻结 BERT 前12层，只训练分类头（防止小样本过拟合）
for name, param in model.named_parameters():
    if 'classifier' not in name:
        param.requires_grad = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

train_dataset = FakeNewsDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

optimizer = AdamW(model.parameters(), lr=2e-5)

# ========== 模型训练 ==========
model.train()
for epoch in range(3):  # ✅ 修改为3轮
    loop = tqdm(train_loader, desc=f'Epoch {epoch + 1}')
    for batch in loop:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loop.set_postfix(loss=loss.item())

# 保存模型
model.save_pretrained('saved_model_frozen')
tokenizer.save_pretrained('saved_model_frozen')

print("✅ 模型训练完成并保存到 saved_model_frozen 文件夹")

# ========== 测试集预测 ==========
test_df = pd.read_csv('data/Atest.csv')
test_df = test_df.astype(str)
test_df["text"] = test_df["text"].apply(cleaning)
test_dataset = FakeNewsDataset(test_df['text'].tolist(), [0]*len(test_df), tokenizer)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

model.eval()
ids = []
probs = []

with torch.no_grad():
    for i, batch in enumerate(tqdm(test_loader, desc="Predicting")):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask)
        prob = f.softmax(outputs.logits, dim=-1)[:, 1]  # label=1的概率
        probs.extend(prob.cpu().numpy())
        ids.extend(test_df.iloc[i*8:(i+1)*8]['id'].tolist())

# 输出预测结果
result = pd.DataFrame({'id': ids, 'prob': probs})
result.to_csv('bert_submit_frozen.csv', index=False, encoding='utf-8')
print("✅ 预测完成，结果已保存为 bert_submit_frozen.csv")
