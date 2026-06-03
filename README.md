# SMS Spam Detection using PyTorch & Bidirectional LSTM

This project is an AI-powered **SMS Spam Filtering System** built with **PyTorch** and **Streamlit**. It utilizes a **Bidirectional Long Short-Term Memory (Bi-LSTM)** neural network architecture to classify text messages as **HAM** (legitimate/safe) or **SPAM** (unsolicited/spam).

---

## 📈 Model Performance & Metrics

The model was trained on the SMS Spam Collection dataset (~5,169 unique samples) and achieved excellent classification results on the test set:

- **Accuracy (Test):** `97.42%`
- **Recall (Spam):** `90.82%`
- **F1 Score (Ham):** `98.52%`

---

## 🚀 Features

- **Real-Time Inference:** Paste any SMS message and get an instant prediction showing whether it is safe (HAM) or spam (SPAM) along with probability scores.
- **Modern UI:** Responsive and modern dark-themed web interface built using **Streamlit** with clean layout, metrics cards, and color-coded results.
- **Preset Examples:** Built-in test samples for quick validation of the classifier (covering prize wins, alerts, and friendly daily texts).
- **Bidirectional LSTM:** Processes text sequences in both directions (forward and backward) to capture complex patterns and context in text.

---

## 🛠️ Model Architecture

The deep learning model is built using PyTorch with the following sequence of layers:
1. **Embedding Layer:** Embeds tokenized text into a 128-dimensional dense vector space.
2. **Bidirectional LSTM:** A 2-layer Bi-LSTM with 256 hidden units and a dropout layer (0.3) to capture temporal dependencies.
3. **Dropout Layer:** Regularization to prevent overfitting.
4. **Fully Connected Layer:** Maps LSTM outputs to a single logit representing the spam probability.
5. **Sigmoid Activation:** Outputs a probability value between `0.0` and `1.0`.

---

## 📁 Project Structure

```text
SMS_Spam_DeepLearning/
├── app.py                      # Main Streamlit web application
├── best_model.pth              # Pre-trained PyTorch weights (LSTM Classifier)
├── spam.csv                    # Dataset used to build the vocabulary
├── SMS_Spam_LSTM_v2.ipynb      # Training & evaluation Jupyter notebook
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.8 or above
- Pip (Python package installer)

### Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/sms-spam-lstm.git
   cd sms-spam-lstm
   ```

2. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   python -m streamlit run app.py
   ```
   *Note: Ensure `best_model.pth` and `spam.csv` are in the root folder before launching.*

4. **Access the application:**
   Open your browser and navigate to `http://localhost:8501`.

---

## 🛡️ License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
