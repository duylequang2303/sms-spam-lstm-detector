# -*- coding: utf-8 -*-
"""
=============================================================================
  ĐỒ ÁN THỰC HÀNH DEEP LEARNING
  ĐỀ TÀI: HỆ THỐNG LỌC TIN NHẮN RÁC (SMS SPAM) SỬ DỤNG MẠNG LSTM
  Giao diện: Streamlit
  Hướng dẫn chạy:
    1. Đặt file best_model.pth vào cùng thư mục với app.py
    2. Chạy lệnh: python -m streamlit run app.py
=============================================================================
"""

import re
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd

# ===========================================================================
# CẤU HÌNH TRANG
# ===========================================================================
st.set_page_config(
    page_title="SMS Spam Detector | Nhóm 6 HUIT",
    page_icon="📱",
    layout="wide"
)

# ===========================================================================
# CSS tuỳ chỉnh
# ===========================================================================
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stHeader"] { background: transparent; }

.result-spam {
    background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
    border: 2px solid #ff4b4b;
    border-radius: 16px;
    padding: 24px 32px;
    text-align: center;
    margin: 16px 0;
}
.result-spam h1 { color: #ff4b4b; font-size: 2.4rem; margin: 0; }
.result-spam p  { color: #ffaaaa; font-size: 1.1rem; margin: 6px 0 0; }

.result-ham {
    background: linear-gradient(135deg, #00c85322, #00c85311);
    border: 2px solid #00c853;
    border-radius: 16px;
    padding: 24px 32px;
    text-align: center;
    margin: 16px 0;
}
.result-ham h1 { color: #00c853; font-size: 2.4rem; margin: 0; }
.result-ham p  { color: #aaffcc; font-size: 1.1rem; margin: 6px 0 0; }

.stat-card {
    background: #1e2130;
    border-radius: 12px;
    padding: 18px 20px;
    text-align: center;
    border: 1px solid #2e3250;
}
.stat-card .val { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
.stat-card .lbl { font-size: 0.85rem; color: #8899aa; margin-top: 4px; }

.sample-ham  { border-left: 4px solid #00c853; background: #0d1f14; border-radius: 8px; padding: 12px 16px; margin: 6px 0; }
.sample-spam { border-left: 4px solid #ff4b4b; background: #1f0d0d; border-radius: 8px; padding: 12px 16px; margin: 6px 0; }
.sample-ham p, .sample-spam p { margin: 0; font-size: 0.92rem; color: #cdd6e0; }

.hero {
    background: linear-gradient(135deg, #1a237e, #0d47a1, #006064);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    text-align: center;
}
.hero h1 { color: white; font-size: 2.2rem; margin: 0 0 8px; }
.hero p  { color: #b3d9ff; font-size: 1rem; margin: 0; }

.bar-label { display: flex; justify-content: space-between; font-size: 0.85rem; color: #8899aa; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# ĐỊNH NGHĨA MODEL & VOCAB
# ===========================================================================

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.split()

class Vocabulary:
    def __init__(self, min_freq=2):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_freq = {}
        self.min_freq = min_freq

    def build(self, tokenized_texts):
        for tokens in tokenized_texts:
            for token in tokens:
                self.word_freq[token] = self.word_freq.get(token, 0) + 1
        idx = len(self.word2idx)
        for word, freq in sorted(self.word_freq.items()):
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def encode(self, tokens):
        return [self.word2idx.get(t, self.word2idx['<UNK>']) for t in tokens]

    def __len__(self):
        return len(self.word2idx)

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers,
                 dropout=0.3, bidirectional=True, pad_idx=0):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0,
                            bidirectional=bidirectional)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_dim * self.num_directions, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embedded = self.embedding(x)
        _, (h_n, _) = self.lstm(embedded)
        hidden = torch.cat((h_n[-2], h_n[-1]), dim=1) if self.bidirectional else h_n[-1]
        return self.sigmoid(self.fc(self.dropout(hidden))).squeeze(1)

def pad_sequence_custom(encoded, max_length, pad_idx=0):
    if len(encoded) >= max_length:
        return encoded[:max_length]
    return encoded + [pad_idx] * (max_length - len(encoded))

MAX_LENGTH, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT = 150, 128, 256, 2, 0.3

@st.cache_resource
def load_model_and_vocab():
    df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'message']
    df = df.drop_duplicates(subset='message').reset_index(drop=True)
    df['tokens'] = df['message'].apply(preprocess_text)
    vocab = Vocabulary(min_freq=2)
    vocab.build(df['tokens'].tolist())
    device = torch.device('cpu')
    model = LSTMClassifier(len(vocab), EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
    model.eval()
    return model, vocab, device

def predict_sms(message, model, vocab, device):
    tokens  = preprocess_text(message)
    encoded = vocab.encode(tokens)
    padded  = pad_sequence_custom(encoded, MAX_LENGTH)
    tensor  = torch.tensor([padded], dtype=torch.long).to(device)
    with torch.no_grad():
        prob = model(tensor).item()
    return ("SPAM" if prob >= 0.5 else "HAM"), prob

# ===========================================================================
# HERO HEADER
# ===========================================================================
st.markdown("""
<div class="hero">
  <h1>📱 SMS Spam Detector</h1>
  <p>Hệ thống phát hiện tin nhắn rác sử dụng <strong>Bidirectional LSTM</strong> &nbsp;·&nbsp;
     PyTorch &nbsp;·&nbsp; Nhóm 6 — HUIT</p>
</div>
""", unsafe_allow_html=True)

# ===========================================================================
# THỐNG KÊ MODEL
# ===========================================================================
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="stat-card"><div class="val">97.42%</div><div class="lbl">Accuracy (Test)</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="stat-card"><div class="val">90.82%</div><div class="lbl">Recall Spam</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="stat-card"><div class="val">98.52%</div><div class="lbl">F1 Ham</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="stat-card"><div class="val">5,169</div><div class="lbl">Mẫu huấn luyện</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ===========================================================================
# LOAD MODEL
# ===========================================================================
try:
    model, vocab, device = load_model_and_vocab()
except FileNotFoundError:
    st.error("❌ Không tìm thấy **best_model.pth** hoặc **spam.csv**. Đặt cả hai vào cùng thư mục rồi chạy lại.")
    st.stop()

# ===========================================================================
# HAI CỘT CHÍNH
# ===========================================================================
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("✏️ Nhập tin nhắn")
    user_input = st.text_area(
        label="msg",
        placeholder="Ví dụ: Congratulations! You've won a £1,000 prize. Call now!",
        height=160,
        label_visibility="collapsed"
    )
    b1, b2 = st.columns([2, 1])
    with b1:
        check = st.button("🔍 Phân tích", use_container_width=True, type="primary")
    with b2:
        if st.button("🗑️ Xóa", use_container_width=True):
            st.rerun()

    st.markdown("**💡 Thử nhanh:**")
    SAMPLES = {
        "🚨 Trúng thưởng":   "WINNER!! You have been selected for a cash prize of $5000! Call 09061701461 now!",
        "🚨 Khuyến mãi":     "FREE entry in 2 a weekly competition to win FA Cup final tkts! Text FA to 87121",
        "🚨 Lừa đảo":        "URGENT! Your account has been compromised. Verify at bit.ly/scam123 immediately",
        "✅ Tin nhắn thường": "Hey, are you coming to the party tonight? Let me know!",
        "✅ Nhắc lịch":       "Reminder: Your appointment is confirmed for tomorrow at 3pm.",
        "✅ Gia đình":        "Hi mom, I will be home for dinner around 7. Can you wait for me?",
    }
    selected = st.selectbox("", list(SAMPLES.keys()), label_visibility="collapsed")
    if st.button("▶️ Dùng mẫu này", use_container_width=True):
        user_input = SAMPLES[selected]
        check = True

with right:
    st.subheader("📊 Kết quả phân tích")
    if check and user_input.strip():
        label, prob = predict_sms(user_input, model, vocab, device)
        spam_pct = prob * 100
        ham_pct  = (1 - prob) * 100

        if label == "SPAM":
            st.markdown(f"""
            <div class="result-spam">
              <h1>🚨 SPAM</h1>
              <p>Xác suất tin nhắn rác: <strong>{spam_pct:.1f}%</strong></p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-ham">
              <h1>✅ HAM</h1>
              <p>Tin nhắn an toàn — xác suất ham: <strong>{ham_pct:.1f}%</strong></p>
            </div>""", unsafe_allow_html=True)

        col_h, col_s = st.columns(2)
        with col_h:
            st.metric("🟢 HAM", f"{ham_pct:.1f}%")
        with col_s:
            st.metric("🔴 SPAM", f"{spam_pct:.1f}%")

        bar_color = "#ff4b4b" if label == "SPAM" else "#00c853"
        st.markdown(f"""
        <div style="background:#1e2130;border-radius:8px;height:18px;overflow:hidden;margin-top:8px">
          <div style="width:{spam_pct:.1f}%;height:100%;background:{bar_color};border-radius:8px"></div>
        </div>
        <div class="bar-label"><span>0% HAM</span><span>SPAM 100%</span></div>
        """, unsafe_allow_html=True)

        st.markdown("**📝 Nội dung:**")
        st.info(f'"{user_input[:200]}{"..." if len(user_input)>200 else ""}"')

    elif check and not user_input.strip():
        st.warning("⚠️ Vui lòng nhập nội dung tin nhắn.")
    else:
        st.markdown("""
        <div style="border:2px dashed #2e3250;border-radius:16px;padding:48px;text-align:center;color:#556677">
          <div style="font-size:3rem">📩</div>
          <div style="margin-top:12px">Nhập tin nhắn bên trái<br>để bắt đầu phân tích</div>
        </div>
        """, unsafe_allow_html=True)

# ===========================================================================
# 6 MẪU TRỰC QUAN
# ===========================================================================
st.divider()
st.subheader("🧪 Ví dụ phân loại — HAM vs SPAM")

spam_examples = [
    "WINNER!! You have been selected for a cash prize of $5000! Call 09061701461 now!",
    "FREE entry in 2 a weekly competition to win FA Cup final tkts! Text FA to 87121",
    "URGENT! Your account has been compromised. Verify at bit.ly/scam123 immediately",
]
ham_examples = [
    "Hey, are you coming to the party tonight? Let me know!",
    "Reminder: Your appointment is confirmed for tomorrow at 3pm.",
    "Hi mom, I will be home for dinner around 7. Can you wait for me?",
]

col_spam, col_ham = st.columns(2)
with col_spam:
    st.markdown("##### 🚨 Tin nhắn rác (SPAM)")
    for msg in spam_examples:
        _, prob_r = predict_sms(msg, model, vocab, device)
        badge = f'<span style="color:#ff4b4b;font-weight:700">SPAM {prob_r*100:.0f}%</span>'
        st.markdown(f'<div class="sample-spam"><p>{msg}</p><p style="margin-top:6px;font-size:0.8rem">{badge}</p></div>', unsafe_allow_html=True)

with col_ham:
    st.markdown("##### ✅ Tin nhắn thường (HAM)")
    for msg in ham_examples:
        _, prob_r = predict_sms(msg, model, vocab, device)
        badge = f'<span style="color:#00c853;font-weight:700">HAM {(1-prob_r)*100:.0f}%</span>'
        st.markdown(f'<div class="sample-ham"><p>{msg}</p><p style="margin-top:6px;font-size:0.8rem">{badge}</p></div>', unsafe_allow_html=True)

# ===========================================================================
# FOOTER
# ===========================================================================
st.divider()
st.markdown("""
<div style="text-align:center;color:#445566;font-size:0.85rem;padding:8px 0 20px">
  Đồ án Thực hành Deep Learning &nbsp;·&nbsp;
  Hệ thống lọc tin nhắn rác Bi-LSTM &nbsp;·&nbsp;
  Nhóm 6 — Trường Đại học Công Thương TP.HCM (HUIT)
</div>
""", unsafe_allow_html=True)
