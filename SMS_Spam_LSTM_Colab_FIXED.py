# -*- coding: utf-8 -*-
"""
=============================================================================
  ĐỒ ÁN THỰC HÀNH DEEP LEARNING
  ĐỀ TÀI: HỆ THỐNG LỌC TIN NHẮN RÁC (SMS SPAM) SỬ DỤNG MẠNG LSTM
  Framework: PyTorch | Ngôn ngữ: Python
  Môi trường: Google Colab (GPU Runtime)
=============================================================================
HƯỚNG DẪN: Chạy các cell tuần tự trên Google Colab:
  - Cell 1: Chạy cell này để import thư viện và kết nối (mount) Google Drive.
            (Hãy đảm bảo file spam.csv đã được upload lên Drive của bạn tại đường dẫn gốc 'My Drive/spam.csv')
  - Các Cell tiếp theo: Tiền xử lý, huấn luyện và đánh giá mô hình.
=============================================================================
"""

# ===========================================================================
# CELL 1: IMPORT THƯ VIỆN VÀ KẾT NỐI GOOGLE DRIVE
# ===========================================================================
import os
import re
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Cấu hình hiển thị
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# Kiểm tra GPU – Google Colab cung cấp GPU miễn phí
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Thiết bị đang sử dụng: {device}")
if device.type == 'cuda':
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

# Kết nối Google Drive
from google.colab import drive
print("[INFO] Đang kết nối với Google Drive...")
drive.mount('/content/drive')

# ===========================================================================
# BƯỚC 1: ĐỌC DỮ LIỆU
# ===========================================================================

# Đường dẫn file trên Google Drive (Hãy chắc chắn rằng file spam.csv nằm ở thư mục gốc của Drive)
DATA_PATH = '/content/drive/MyDrive/spam.csv'

# Đọc CSV với encoding latin-1 (tập dữ liệu SMS Spam Collection dùng encoding này)
df = pd.read_csv(DATA_PATH, encoding='latin-1')
print(f"[INFO] Kích thước tập dữ liệu gốc: {df.shape}")
print(f"[INFO] Các cột hiện có: {list(df.columns)}")

# ===========================================================================
# CELL: LÀM SẠCH DỮ LIỆU
# ===========================================================================

# Chỉ giữ lại 2 cột chính: 'v1' (nhãn) và 'v2' (nội dung tin nhắn)
# Loại bỏ các cột trống dư thừa (Unnamed: 2, 3, 4)
df = df[['v1', 'v2']]
df.columns = ['label', 'message']  # Đặt lại tên cột cho dễ hiểu

# Chuyển đổi nhãn: 'ham' -> 0 (tin nhắn thường), 'spam' -> 1 (tin nhắn rác)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Loại bỏ các dòng trùng lặp (nếu có)
duplicates_before = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print(f"[INFO] Số dòng trùng lặp đã loại bỏ: {duplicates_before}")

# Kiểm tra dữ liệu sau khi làm sạch
print(f"[INFO] Kích thước sau khi làm sạch: {df.shape}")
print(f"\n[INFO] Phân bố nhãn:")
print(df['label'].value_counts())
spam_ratio = df['label'].mean()
print(f"\nTỷ lệ spam: {spam_ratio*100:.2f}%")
print(f"Tỷ lệ ham:  {(1-spam_ratio)*100:.2f}%")

# Hiển thị mẫu dữ liệu
print("\n[INFO] 10 mẫu dữ liệu đầu tiên:")
print(df.head(10))

# ===========================================================================
# CELL: TRỰC QUAN HÓA PHÂN BỐ DỮ LIỆU
# ===========================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Biểu đồ 1: Phân bố nhãn
colors = ['#2ecc71', '#e74c3c']
label_counts = df['label'].value_counts()
axes[0].bar(['Ham (0)', 'Spam (1)'], label_counts.values, color=colors, edgecolor='black', linewidth=0.8)
axes[0].set_title('Phân bố nhãn trong tập dữ liệu', fontweight='bold', fontsize=14)
axes[0].set_ylabel('Số lượng tin nhắn')
for i, v in enumerate(label_counts.values):
    axes[0].text(i, v + 30, str(v), ha='center', fontweight='bold', fontsize=13)

# Biểu đồ 2: Phân bố độ dài tin nhắn theo nhãn
df['msg_length'] = df['message'].apply(len)
df[df['label'] == 0]['msg_length'].hist(ax=axes[1], bins=50, alpha=0.7, color='#2ecc71', label='Ham')
df[df['label'] == 1]['msg_length'].hist(ax=axes[1], bins=50, alpha=0.7, color='#e74c3c', label='Spam')
axes[1].set_title('Phân bố độ dài tin nhắn', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Số ký tự')
axes[1].set_ylabel('Tần suất')
axes[1].legend()

plt.tight_layout()
plt.show()

# ===========================================================================
# BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU VĂN BẢN (TEXT PREPROCESSING & EMBEDDING)
# ===========================================================================

# --- 2.1 Hàm tiền xử lý văn bản ---
def preprocess_text(text):
    """
    Tiền xử lý văn bản:
    - Chuyển thành chữ thường (lowercase)
    - Loại bỏ ký tự đặc biệt, dấu câu, số
    - Tokenize: tách từ cơ bản bằng khoảng trắng
    """
    text = text.lower()                          # Chuyển thành chữ thường
    text = re.sub(r'[^a-z\s]', '', text)         # Chỉ giữ lại chữ cái và khoảng trắng
    text = re.sub(r'\s+', ' ', text).strip()     # Loại bỏ khoảng trắng thừa
    tokens = text.split()                        # Tokenize: tách từ theo khoảng trắng
    return tokens

# Áp dụng hàm tiền xử lý lên toàn bộ tập dữ liệu
df['tokens'] = df['message'].apply(preprocess_text)

print("[INFO] Ví dụ sau khi tiền xử lý:")
for i in range(3):
    lbl = df['label'].iloc[i]
    tks = df['tokens'].iloc[i][:10]
    print(f"  [{lbl}] {tks}...")

# --- 2.2 Xây dựng bộ từ vựng (Vocabulary) ---
class Vocabulary:
    """
    Lớp quản lý bộ từ vựng.
    - <PAD>: Token đệm (padding) để các chuỗi có cùng độ dài -> index 0
    - <UNK>: Token đại diện cho từ không có trong bộ từ vựng -> index 1
    - min_freq: Tần suất tối thiểu để từ được đưa vào bộ từ vựng
    """
    def __init__(self, min_freq=2):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}  # Ánh xạ từ -> chỉ số
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}   # Ánh xạ chỉ số -> từ
        self.word_freq = {}                         # Đếm tần suất xuất hiện của từ
        self.min_freq = min_freq                    # Ngưỡng tần suất tối thiểu

    def build(self, tokenized_texts):
        """Xây dựng bộ từ vựng từ danh sách các chuỗi đã tokenize."""
        # Bước 1: Đếm tần suất từ
        for tokens in tokenized_texts:
            for token in tokens:
                self.word_freq[token] = self.word_freq.get(token, 0) + 1

        # Bước 2: Chỉ giữ lại các từ có tần suất >= min_freq
        idx = len(self.word2idx)
        for word, freq in sorted(self.word_freq.items()):
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

        print(f"[INFO] Tổng số từ duy nhất (trước lọc): {len(self.word_freq)}")
        print(f"[INFO] Kích thước bộ từ vựng (sau lọc min_freq={self.min_freq}): {len(self.word2idx)}")

    def encode(self, tokens):
        """Chuyển danh sách token thành danh sách chỉ số số học."""
        return [self.word2idx.get(token, self.word2idx['<UNK>']) for token in tokens]

    def __len__(self):
        return len(self.word2idx)

# Xây dựng bộ từ vựng từ toàn bộ tập dữ liệu
# min_freq=2: Chỉ giữ từ xuất hiện ít nhất 2 lần (loại bỏ từ hiếm/nhiễu)
vocab = Vocabulary(min_freq=2)
vocab.build(df['tokens'].tolist())

# --- 2.3 Số hóa (Numericalization) ---
# Chuyển mỗi chuỗi token thành chuỗi các chỉ số số học tương ứng
df['encoded'] = df['tokens'].apply(vocab.encode)

print(f"\n[INFO] Ví dụ số hóa:")
tokens_example = df['tokens'].iloc[0][:8]
encoded_example = df['encoded'].iloc[0][:8]
print(f"  Tokens:  {tokens_example}")
print(f"  Encoded: {encoded_example}")

# --- 2.4 Padding/Truncating ---
# MAX_LENGTH: Độ dài chuỗi cố định (số từ tối đa trong mỗi tin nhắn)
# Tin nhắn ngắn hơn sẽ được đệm bằng <PAD> (index 0)
# Tin nhắn dài hơn sẽ bị cắt bớt (truncate)
MAX_LENGTH = 150  # Đủ bao phủ hầu hết tin nhắn trong tập SMS Spam

def pad_sequence_custom(encoded, max_length, pad_idx=0):
    """Padding hoặc cắt chuỗi về độ dài cố định max_length."""
    if len(encoded) >= max_length:
        return encoded[:max_length]           # Truncate nếu quá dài
    else:
        return encoded + [pad_idx] * (max_length - len(encoded))  # Pad nếu quá ngắn

df['padded'] = df['encoded'].apply(lambda x: pad_sequence_custom(x, MAX_LENGTH))

# Kiểm tra kích thước sau padding
padded_len = len(df['padded'].iloc[0])
print(f"\n[INFO] MAX_LENGTH = {MAX_LENGTH}")
print(f"[INFO] Độ dài chuỗi sau padding: {padded_len} (tất cả đều bằng nhau)")

# --- 2.5 Chia dữ liệu: Train (70%), Validation (15%), Test (15%) ---
# Sử dụng stratified split để giữ nguyên tỷ lệ nhãn ham/spam trong mỗi tập

X = np.array(df['padded'].tolist())  # Ma trận đầu vào (N x MAX_LENGTH)
y = np.array(df['label'].tolist())   # Vector nhãn (N,)

# Bước 1: Tách 70% Train, 30% còn lại (tạm thời)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Bước 2: Tách 30% còn lại thành 50-50 -> mỗi phần = 15% tổng
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"\n[INFO] Phân chia dữ liệu (stratified split):")
print(f"  Train:      {X_train.shape[0]} mẫu  | Tỷ lệ spam: {y_train.mean()*100:.2f}%")
print(f"  Validation: {X_val.shape[0]} mẫu  | Tỷ lệ spam: {y_val.mean()*100:.2f}%")
print(f"  Test:       {X_test.shape[0]} mẫu  | Tỷ lệ spam: {y_test.mean()*100:.2f}%")

# --- 2.6 Tạo PyTorch Dataset & DataLoader ---
class SMSDataset(Dataset):
    """
    PyTorch Dataset cho bài toán phân loại SMS.
    Mỗi mẫu gồm: (tensor đầu vào đã padding, nhãn 0/1)
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)     # Input: chuỗi chỉ số (int64)
        self.y = torch.tensor(y, dtype=torch.float32)   # Label: giá trị thực (float32) cho BCELoss

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# BATCH_SIZE: Số lượng mẫu trong mỗi batch khi huấn luyện
BATCH_SIZE = 64

train_dataset = SMSDataset(X_train, y_train)
val_dataset   = SMSDataset(X_val, y_val)
test_dataset  = SMSDataset(X_test, y_test)

# DataLoader: Tự động chia dữ liệu thành các batch và xáo trộn (shuffle) khi huấn luyện
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

print(f"\n[INFO] DataLoader đã sẵn sàng:")
print(f"  Train: {len(train_loader)} batches | Batch size: {BATCH_SIZE}")
print(f"  Val:   {len(val_loader)} batches")
print(f"  Test:  {len(test_loader)} batches")

# ===========================================================================
# BƯỚC 3: ĐỊNH NGHĨA KIẾN TRÚC MÔ HÌNH LSTM BẰNG PYTORCH
# ===========================================================================

class LSTMClassifier(nn.Module):
    """
    Kiến trúc mạng LSTM cho bài toán phân loại SMS Spam.

    Luồng dữ liệu:
      Input (batch, seq_len)
        -> Embedding (batch, seq_len, embed_dim)
        -> LSTM (batch, seq_len, hidden_dim * num_directions)
        -> Lấy hidden state cuối cùng
        -> Dropout
        -> Linear (fully connected)
        -> Sigmoid -> Xác suất [0, 1]

    Tham số:
      vocab_size   : Kích thước bộ từ vựng (số từ duy nhất + PAD + UNK)
      embed_dim    : Số chiều của vector embedding (biểu diễn mỗi từ)
      hidden_dim   : Số chiều hidden state của LSTM (độ rộng bộ nhớ LSTM)
      num_layers   : Số tầng LSTM xếp chồng (stacked LSTM layers)
      dropout      : Tỷ lệ dropout giữa các tầng LSTM (chống overfitting)
      bidirectional: Sử dụng LSTM 2 chiều (đọc chuỗi từ trái->phải VÀ phải->trái)
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers,
                 dropout=0.3, bidirectional=True, pad_idx=0):
        super(LSTMClassifier, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        # num_directions = 2 nếu bidirectional, = 1 nếu chỉ 1 chiều
        self.num_directions = 2 if bidirectional else 1

        # Tầng Embedding: Biến đổi chỉ số từ (integer) -> vector dày đặc (dense vector)
        # padding_idx=pad_idx: Vector embedding cho token <PAD> luôn = 0 (không cập nhật)
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )

        # Tầng LSTM: Mạng bộ nhớ dài-ngắn hạn
        # batch_first=True: Input có shape (batch, seq_len, embed_dim)
        # dropout: Áp dụng dropout giữa các tầng LSTM (chỉ khi num_layers > 1)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Tầng Dropout: Ngắt ngẫu nhiên một số neuron để chống overfitting
        self.dropout = nn.Dropout(p=dropout)

        # Tầng Fully Connected (Linear): Ánh xạ từ hidden state -> 1 giá trị đầu ra
        # Input: hidden_dim * num_directions (vì bidirectional nối 2 chiều lại)
        self.fc = nn.Linear(hidden_dim * self.num_directions, 1)

        # Hàm Sigmoid: Chuyển đầu ra thành xác suất trong khoảng [0, 1]
        # 0 = ham (tin nhắn thường), 1 = spam (tin nhắn rác)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Lan truyền thuận (Forward Pass).
        x: tensor shape (batch_size, seq_len) – chuỗi chỉ số từ đã padding
        """
        # Bước 1: Embedding – (batch, seq_len) -> (batch, seq_len, embed_dim)
        embedded = self.embedding(x)

        # Bước 2: LSTM – xử lý chuỗi tuần tự
        # lstm_out: (batch, seq_len, hidden_dim * num_directions)
        # (h_n, c_n): hidden state và cell state ở bước thời gian cuối cùng
        lstm_out, (h_n, c_n) = self.lstm(embedded)

        # Bước 3: Lấy hidden state cuối cùng từ tất cả các tầng và chiều
        # h_n shape: (num_layers * num_directions, batch, hidden_dim)
        if self.bidirectional:
            # Nối hidden state của chiều thuận (forward) và chiều ngược (backward)
            # ở tầng LSTM cuối cùng
            hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)  # (batch, hidden_dim * 2)
        else:
            hidden = h_n[-1]  # (batch, hidden_dim)

        # Bước 4: Dropout + Fully Connected + Sigmoid
        hidden = self.dropout(hidden)
        output = self.fc(hidden)           # (batch, 1)
        output = self.sigmoid(output)      # (batch, 1) – xác suất [0, 1]

        return output.squeeze(1)           # (batch,) – loại bỏ chiều thừa

# --- Khởi tạo mô hình ---
# Siêu tham số (Hyperparameters)
VOCAB_SIZE  = len(vocab)      # Kích thước bộ từ vựng
EMBED_DIM   = 128             # Số chiều embedding (128 hoặc 256 là phổ biến)
HIDDEN_DIM  = 256             # Số chiều hidden state LSTM
NUM_LAYERS  = 2               # Số tầng LSTM xếp chồng
DROPOUT     = 0.3             # Tỷ lệ dropout (30%)
BIDIRECTIONAL = True          # Sử dụng Bidirectional LSTM
PAD_IDX     = 0               # Index của token <PAD>

model = LSTMClassifier(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    bidirectional=BIDIRECTIONAL,
    pad_idx=PAD_IDX
).to(device)

# In kiến trúc mô hình
print("=" * 60)
print("KIẾN TRÚC MÔ HÌNH LSTM")
print("=" * 60)
print(model)

# Đếm tổng số tham số (parameters) của mô hình
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n[INFO] Tổng tham số: {total_params:,}")
print(f"[INFO] Tham số huấn luyện được: {trainable_params:,}")

# ===========================================================================
# BƯỚC 4: HUẤN LUYỆN MÔ HÌNH (TRAINING LOOP)
# ===========================================================================

# --- 4.1 Cấu hình huấn luyện ---

# Xử lý DATA IMBALANCE (Mất cân bằng dữ liệu):
# Nhãn 'spam' chỉ chiếm ~13.4% -> Mô hình có xu hướng dự đoán 'ham' nhiều hơn
# pos_weight: Tăng trọng số cho lớp thiểu số (spam) trong hàm mất mát
# Công thức: pos_weight = số_mẫu_ham / số_mẫu_spam
num_ham  = (y_train == 0).sum()
num_spam = (y_train == 1).sum()
pos_weight_value = float(num_ham / num_spam)  # Đảm bảo Python float, tránh lỗi dtype với torch.where 
                                               # Ví dụ: ~6.5 -> Phạt sai spam nặng hơn 6.5 lần
print(f"[INFO] pos_weight (trọng số lớp spam): {pos_weight_value:.4f}")
print(f"       (Ham: {num_ham} mẫu | Spam: {num_spam} mẫu)")

# Hàm mất mát: Binary Cross-Entropy Loss
# reduction='none': Tính loss riêng từng mẫu để áp dụng weight xử lý imbalance
criterion = nn.BCELoss(reduction='none')

# Optimizer: Adam – thuật toán tối ưu phổ biến nhất cho Deep Learning
# lr (learning rate): Tốc độ học – bước nhảy mỗi lần cập nhật trọng số
LEARNING_RATE = 0.001
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Learning Rate Scheduler: Giảm lr khi val_loss không cải thiện sau 3 epoch
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)

# Số epoch huấn luyện
NUM_EPOCHS = 20

# Đường dẫn lưu mô hình tốt nhất
MODEL_SAVE_PATH = '/content/drive/MyDrive/best_model.pth'

# --- 4.2 Hàm huấn luyện 1 epoch ---
def train_one_epoch(model, dataloader, criterion, optimizer, device, pos_weight_val):
    """
    Huấn luyện mô hình qua 1 epoch.
    Trả về: (average_loss, accuracy) trên tập train
    """
    model.train()  # Chuyển sang chế độ huấn luyện (bật Dropout)
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_X, batch_y in dataloader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # Forward pass
        outputs = model(batch_X)            # Dự đoán xác suất (batch,)
        loss_unreduced = criterion(outputs, batch_y)  # Loss chưa trung bình

        # Áp dụng trọng số cho mẫu spam (xử lý data imbalance)
        weights = torch.where(batch_y == 1, pos_weight_val, 1.0)
        loss = (loss_unreduced * weights).mean()

        # Backward pass + cập nhật trọng số
        optimizer.zero_grad()               # Xóa gradient cũ
        loss.backward()                     # Tính gradient (lan truyền ngược)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # Gradient clipping – tránh exploding gradient
        optimizer.step()                    # Cập nhật trọng số mô hình

        # Thống kê
        total_loss += loss.item() * batch_X.size(0)
        preds = (outputs >= 0.5).long()     # Ngưỡng 0.5: >= 0.5 -> spam (1), < 0.5 -> ham (0)
        correct += (preds == batch_y.long()).sum().item()
        total += batch_y.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

# --- 4.3 Hàm đánh giá trên tập Validation ---
def evaluate(model, dataloader, criterion, device, pos_weight_val):
    """
    Đánh giá mô hình trên tập validation/test.
    Trả về: (average_loss, accuracy)
    """
    model.eval()  # Chuyển sang chế độ đánh giá (tắt Dropout)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # Không cần tính gradient khi đánh giá
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X)
            loss_unreduced = criterion(outputs, batch_y)
            weights = torch.where(batch_y == 1, pos_weight_val, 1.0)
            loss = (loss_unreduced * weights).mean()

            total_loss += loss.item() * batch_X.size(0)
            preds = (outputs >= 0.5).long()
            correct += (preds == batch_y.long()).sum().item()
            total += batch_y.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

# --- 4.4 Vòng lặp huấn luyện chính ---
print("\n" + "=" * 70)
print("BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH")
print("=" * 70)

# Lưu lịch sử huấn luyện để vẽ biểu đồ
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [],   'val_acc': []
}

best_val_loss = float('inf')  # Khởi tạo loss tốt nhất = vô cực
best_model_state = None
epochs_no_improve = 0         # Đếm số epoch không cải thiện (cho Early Stopping)
PATIENCE = 7                  # Early Stopping: Dừng nếu 7 epoch liên tiếp không cải thiện

for epoch in range(1, NUM_EPOCHS + 1):
    # Huấn luyện
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device, pos_weight_value
    )

    # Đánh giá trên tập Validation
    val_loss, val_acc = evaluate(
        model, val_loader, criterion, device, pos_weight_value
    )

    # Cập nhật learning rate scheduler
    scheduler.step(val_loss)

    # Lưu lịch sử
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    # In kết quả mỗi epoch
    marker = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        marker = " ★ Best model saved!"
    else:
        epochs_no_improve += 1

    print(f"Epoch [{epoch:02d}/{NUM_EPOCHS}] | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}{marker}")

    # Early Stopping: Dừng huấn luyện sớm nếu không cải thiện
    if epochs_no_improve >= PATIENCE:
        print(f"\n[INFO] Early Stopping! Không cải thiện sau {PATIENCE} epoch liên tiếp.")
        break

# Lưu trọng số mô hình tốt nhất ra file .pth
torch.save(best_model_state, MODEL_SAVE_PATH)
print(f"\n[INFO] Đã lưu mô hình tốt nhất tại: {MODEL_SAVE_PATH}")
print(f"[INFO] Best Validation Loss: {best_val_loss:.4f}")

# ===========================================================================
# CELL: VẼ BIỂU ĐỒ QUÁ TRÌNH HUẤN LUYỆN (TRAINING CURVES)
# ===========================================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

epochs_range = range(1, len(history['train_loss']) + 1)

# Biểu đồ Loss
axes[0].plot(epochs_range, history['train_loss'], 'o-', color='#3498db', label='Train Loss', linewidth=2, markersize=5)
axes[0].plot(epochs_range, history['val_loss'],   's-', color='#e74c3c', label='Validation Loss', linewidth=2, markersize=5)
axes[0].set_title('Loss qua các Epoch', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=12)
axes[0].grid(True, alpha=0.3)

# Biểu đồ Accuracy
axes[1].plot(epochs_range, history['train_acc'], 'o-', color='#3498db', label='Train Accuracy', linewidth=2, markersize=5)
axes[1].plot(epochs_range, history['val_acc'],   's-', color='#e74c3c', label='Validation Accuracy', linewidth=2, markersize=5)
axes[1].set_title('Accuracy qua các Epoch', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend(fontsize=12)
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim([0.85, 1.01])

plt.tight_layout()
plt.show()

# ===========================================================================
# BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP DỮ LIỆU TEST
# ===========================================================================

# --- 5.1 Load mô hình tốt nhất ---
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True))
model.eval()
print("[INFO] Đã load mô hình tốt nhất từ file:", MODEL_SAVE_PATH)

# --- 5.2 Dự đoán trên tập Test ---
all_preds = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        preds = (outputs >= 0.5).long().cpu().numpy()
        labels = batch_y.long().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels)

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# --- 5.3 Tính toán các độ đo đánh giá ---
accuracy  = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall    = recall_score(all_labels, all_preds)
f1        = f1_score(all_labels, all_preds)

print("\n" + "=" * 60)
print("KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
print("=" * 60)
print(f"  Accuracy  (Độ chính xác tổng thể) : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Precision (Độ chính xác dương tính): {precision:.4f}  ({precision*100:.2f}%)")
print(f"  Recall    (Độ nhạy / Độ phủ)      : {recall:.4f}  ({recall*100:.2f}%)")
print(f"  F1-Score  (Trung bình điều hòa)   : {f1:.4f}  ({f1*100:.2f}%)")

# --- 5.4 Classification Report chi tiết ---
print("\n" + "-" * 60)
print("CLASSIFICATION REPORT CHI TIẾT")
print("-" * 60)
target_names = ['Ham (0)', 'Spam (1)']
print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))

# --- 5.5 Confusion Matrix (Ma trận nhầm lẫn) ---
cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,                    # Hiển thị giá trị trong ô
    fmt='d',                       # Định dạng số nguyên
    cmap='Blues',                  # Bảng màu
    xticklabels=target_names,
    yticklabels=target_names,
    annot_kws={'size': 16, 'fontweight': 'bold'},
    linewidths=1,
    linecolor='white',
    cbar_kws={'label': 'Số lượng mẫu'}
)
ax.set_xlabel('Nhãn Dự đoán (Predicted)', fontsize=13, fontweight='bold')
ax.set_ylabel('Nhãn Thực tế (Actual)', fontsize=13, fontweight='bold')
ax.set_title('Ma Trận Nhầm Lẫn (Confusion Matrix) - Tập Test',
             fontsize=15, fontweight='bold', pad=15)

# Thêm chú thích giải nghĩa các ô trong confusion matrix
plt.figtext(0.5, -0.05,
    'TN (True Negative): Ham đoán đúng | FP (False Positive): Ham bị đoán nhầm thành Spam\n'
    'FN (False Negative): Spam bị bỏ sót | TP (True Positive): Spam phát hiện đúng',
    ha='center', fontsize=10, style='italic', color='gray')

plt.tight_layout()
plt.show()

# ===========================================================================
# CELL BỔ SUNG: THỬ NGHIỆM DỰ ĐOÁN VỚI TIN NHẮN MỚI
# ===========================================================================

def predict_sms(message, model, vocab, max_length=MAX_LENGTH, device=device):
    """
    Dự đoán 1 tin nhắn SMS mới là Ham hay Spam.

    Args:
        message: Chuỗi văn bản tin nhắn SMS cần kiểm tra
        model: Mô hình LSTM đã huấn luyện
        vocab: Bộ từ vựng đã xây dựng

    Returns:
        (nhãn, xác_suất_spam)
    """
    model.eval()

    # Tiền xử lý
    tokens = preprocess_text(message)
    encoded = vocab.encode(tokens)
    padded = pad_sequence_custom(encoded, max_length)

    # Chuyển thành tensor và dự đoán
    input_tensor = torch.tensor([padded], dtype=torch.long).to(device)
    with torch.no_grad():
        prob = model(input_tensor).item()

    if prob >= 0.5:
        label = "SPAM"
    else:
        label = "HAM"
    return label, prob

# --- Thử nghiệm với một số tin nhắn mẫu ---
test_messages = [
    "Hey, are you coming to the party tonight?",
    "WINNER!! You have been selected for a cash prize of $5000! Call 09061701461 now!",
    "Reminder: Your appointment is at 3pm tomorrow.",
    "FREE entry to win a brand new iPhone! Text WIN to 80085 now!",
    "Can you pick up some groceries on your way home?",
    "Congratulations! You have won a free vacation. Claim at www.freeprize.com",
    "Hi mom, I will be home for dinner around 7.",
    "URGENT! Your account has been compromised. Click here to verify: bit.ly/scam123",
]

print("\n" + "=" * 70)
print("THỬ NGHIỆM DỰ ĐOÁN VỚI TIN NHẮN MỚI")
print("=" * 70)

for msg in test_messages:
    label, prob = predict_sms(msg, model, vocab)
    short_msg = msg[:80]
    if len(msg) > 80:
        short_msg = short_msg + "..."
    print(f"\n  [{label}] (Spam prob: {prob:.4f})")
    print(f'  "{short_msg}"')

# ===========================================================================
# CELL BỔ SUNG: TỔNG HỢP SIÊU THAM SỐ VÀ KẾT QUẢ
# ===========================================================================

print("\n" + "=" * 70)
print("TỔNG HỢP CẤU HÌNH VÀ KẾT QUẢ")
print("=" * 70)

bi_label = 'LSTM (Bidirectional)' if BIDIRECTIONAL else 'LSTM'
summary_data = {
    'Tham số': [
        'Kiến trúc mô hình', 'Embedding Dim', 'Hidden Dim', 'Số tầng LSTM',
        'Bidirectional', 'Dropout', 'Max Sequence Length', 'Batch Size',
        'Learning Rate', 'Optimizer', 'Loss Function', 'Kích thước từ vựng',
        'Tổng tham số mô hình',
        '---', 'Accuracy', 'Precision', 'Recall', 'F1-Score'
    ],
    'Giá trị': [
        bi_label, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS,
        BIDIRECTIONAL, DROPOUT, MAX_LENGTH, BATCH_SIZE,
        LEARNING_RATE, 'Adam', 'BCELoss + pos_weight', len(vocab),
        f"{trainable_params:,}",
        '---',
        f"{accuracy:.4f} ({accuracy*100:.2f}%)",
        f"{precision:.4f} ({precision*100:.2f}%)",
        f"{recall:.4f} ({recall*100:.2f}%)",
        f"{f1:.4f} ({f1*100:.2f}%)"
    ]
}

df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))

print("\n" + "=" * 70)
print("HOÀN THÀNH! Mô hình đã được huấn luyện và đánh giá thành công.")
print("=" * 70)

# ===========================================================================
# CELL CUỐI: CHẠY GIAO DIỆN STREAMLIT TRÊN GOOGLE COLAB (QUA NGROK)
# ===========================================================================
# Hướng dẫn:
#   1. Đăng ký tài khoản miễn phí tại https://ngrok.com
#   2. Vào Dashboard -> Your Authtoken -> copy token
#   3. Thay YOUR_NGROK_TOKEN_HERE bên dưới bằng token vừa copy
#   4. Chạy cell này -> Colab sẽ in ra 1 link public -> mở link đó trên trình duyệt

# Cài thư viện
import subprocess
subprocess.run(["pip", "install", "streamlit", "pyngrok", "-q"], check=True)

# Upload file app.py lên Colab
print("[INFO] Hãy upload file app.py khi hộp thoại hiện ra...")
from google.colab import files
files.upload()  # Chọn file app.py từ máy tính

# Xác thực ngrok (thay token của bạn vào đây)
NGROK_TOKEN = "YOUR_NGROK_TOKEN_HERE"
subprocess.run(["ngrok", "authtoken", NGROK_TOKEN], check=True)

# Chạy Streamlit ngầm
import threading, time
def run_streamlit():
    subprocess.run(["streamlit", "run", "app.py", "--server.port=8501",
                    "--server.headless=true"])

t = threading.Thread(target=run_streamlit, daemon=True)
t.start()
time.sleep(4)  # Chờ Streamlit khởi động

# Tạo link public qua ngrok
from pyngrok import ngrok
public_url = ngrok.connect(8501)
print("\n" + "=" * 60)
print("🌐 Truy cập giao diện tại:", public_url)
print("=" * 60)
print("⚠️  Giữ nguyên session Colab, đừng đóng tab này!")
