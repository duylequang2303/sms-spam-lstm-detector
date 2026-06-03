================================================================
  ĐỒ ÁN THỰC HÀNH DEEP LEARNING
  HỆ THỐNG LỌC TIN NHẮN RÁC (SMS SPAM) – LSTM + PyTorch
================================================================

CẤU TRÚC THƯ MỤC
-----------------
SMS_Spam_DeepLearning/
├── SMS_Spam_LSTM_Colab_FIXED.py   # Code train model (chạy trên Google Colab)
├── spam.csv                        # Tập dữ liệu SMS Spam Collection (5572 tin nhắn)
├── app.py                          # Giao diện Streamlit
├── requirements.txt                # Danh sách thư viện
├── README.txt                      # File này
└── best_model.pth                  # Model đã train (tải về từ Google Drive sau khi train)


BƯỚC 1 – TRAIN MODEL TRÊN GOOGLE COLAB
----------------------------------------
1. Truy cập https://colab.research.google.com
2. Upload file spam.csv lên Google Drive (thư mục gốc My Drive)
3. Mở file SMS_Spam_LSTM_Colab_FIXED.py, copy toàn bộ code vào 1 notebook mới
4. Chọn Runtime > Change runtime type > GPU (T4)
5. Chạy từng cell từ trên xuống dưới
6. Sau khi train xong, file best_model.pth sẽ tự lưu vào Google Drive (My Drive/best_model.pth)
7. Tải best_model.pth về máy, đặt vào cùng thư mục với app.py


BƯỚC 2 – CHẠY GIAO DIỆN STREAMLIT
------------------------------------
Yêu cầu: Python 3.9+ đã cài sẵn

1. Mở terminal/cmd, di chuyển vào thư mục dự án:
   cd đường_dẫn/SMS_Spam_DeepLearning

2. Cài đặt thư viện:
   pip install -r requirements.txt

3. Đảm bảo file best_model.pth đã có trong thư mục này

4. Chạy ứng dụng:
   streamlit run app.py

5. Trình duyệt tự mở tại http://localhost:8501


THÔNG TIN MÔ HÌNH
------------------
- Kiến trúc    : Bidirectional LSTM (2 tầng)
- Embedding Dim: 128
- Hidden Dim   : 256
- Dropout      : 0.3
- Max Length   : 150 tokens
- Optimizer    : Adam (lr=0.001)
- Loss         : BCELoss + pos_weight (xử lý mất cân bằng dữ liệu)
- Epochs       : Tối đa 20 (có Early Stopping)
================================================================
