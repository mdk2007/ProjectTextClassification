# 🎬 Sentiment Analysis on Movie Reviews (Phân tích Cảm xúc Đánh giá Phim)
### An End-to-End NLP & Text Classification Project for Introduction to AI (Nhập môn Trí tuệ Nhân tạo)

---

## 📌 Project Overview / Tổng quan Dự án

Text classification is one of the fundamental tasks in Natural Language Processing (NLP). This project builds a complete, transparent pipeline that converts unstructured English movie reviews into numerical vector representations and classifies audience sentiment into **Positive** or **Negative**.

Using the **IMDb 50,000 Movie Reviews Dataset**, the system implements:
1. **Negation-Aware Text Preprocessing**: HTML tag removal, contraction expansion, negation-preserving stopword filtering, and WordNet lemmatization via `NLTK`.
2. **Feature Extraction (TF-IDF)**: Transforming cleaned text into a 10,000-dimensional sparse vector space using unigrams and bigrams (`ngram_range=(1, 2)`).
3. **Statistical Classification (Logistic Regression)**: Training a linear discriminative classifier with Sigmoid probability calibration.
4. **Interactive Web Application (Streamlit)**: A real-time interface allowing users to test custom movie reviews, inspect every mathematical step ($w_i \times x_i$), and explore model evaluation metrics.

---

## 🏛️ Tech Stack & Architecture / Công nghệ Sử dụng

| Thành phần (Component) | Công nghệ (Tech Stack) | Mục đích (Purpose) |
|---|---|---|
| **Data Processing** | `pandas`, `numpy` | Đọc, lọc và xử lý dữ liệu bảng & ma trận thưa |
| **NLP Preprocessing** | `nltk`, `re` | Xóa thẻ HTML, tách từ viết tắt, bảo toàn từ phủ định & Lemmatization |
| **Feature Extraction** | `scikit-learn` (`TfidfVectorizer`) | Biểu diễn văn bản thành vector TF-IDF (10,000 n-grams) |
| **Classification Model** | `scikit-learn` (`LogisticRegression`) | Phân loại cảm xúc nhị phân (Positive / Negative) |
| **Model Persistence** | `joblib` | Lưu trữ bộ từ điển TF-IDF và trọng số mô hình đã huấn luyện |
| **Interactive Web UI** | `streamlit`, `altair` | Giao diện trực quan hóa dự đoán và từng bước tính toán |

---

## 🗂️ Directory Structure / Cấu trúc Thư mục

```plaintext
ProjectTextClassification/
├── data/
│   ├── IMDB Dataset.csv              # Dữ liệu gốc 50.000 đánh giá phim IMDb
│   └── cleaned_imdb_dataset.csv      # Dữ liệu đã tiền xử lý & Lemmatization (cached)
├── models/
│   ├── tfidf_vectorizer.joblib       # Trọng số TF-IDF Vectorizer đã fit
│   ├── logistic_regression.joblib    # Mô hình Logistic Regression đã huấn luyện
│   ├── metrics.json                  # Các chỉ số đánh giá (Accuracy, Precision, Recall, F1, ROC-AUC)
│   ├── top_features.json             # Top từ khóa mang trọng số tích cực/tiêu cực nhất
│   └── summary.json                  # Thông tin tổng hợp lần huấn luyện
├── src/
│   ├── __init__.py
│   ├── preprocess.py                 # Pipeline tiền xử lý NLP & giải thích từng bước
│   └── train.py                      # Huấn luyện TF-IDF + Logistic Regression & lưu artifacts
├── app.py                            # Ứng dụng Web tương tác bằng Streamlit
├── requirements.txt                  # Danh sách thư viện cần thiết
└── README.md                         # Tài liệu hướng dẫn dự án
```

---

## 🔬 Implementation Pipeline / Quy trình Xử lý

```mermaid
flowchart LR
    A["Raw Movie Review<br>(HTML, Contractions)"] --> B["NLP Preprocessing<br>(Keep Negations, Lemmatize)"]
    B --> C["TF-IDF Vectorizer<br>(Unigrams & Bigrams)"]
    C --> D["Sparse Matrix<br>X ∈ R^(N x 10,000)"]
    D --> E["Logistic Regression<br>P(Y=1|x) = σ(w^T x + b)"]
    E --> F["Streamlit Web App<br>(Live Prediction & Math Explorer)"]
```

### 1. Data Preprocessing (`src/preprocess.py`)
* **HTML & Contraction Cleaning**: Xóa các thẻ HTML nhiễu (`<br />`) và mở rộng từ viết tắt (`won't` $\rightarrow$ `will not`, `can't` $\rightarrow$ `can not`, `wasn't` $\rightarrow$ `was not`).
* **Preserving Negations (Bảo toàn Từ phủ định)**: Giữ lại 11 từ phủ định quan trọng (`not`, `no`, `never`, `nor`, `hardly`, `barely`...) thay vì loại bỏ như stopword thông thường để tránh làm đảo ngược ý nghĩa câu (ví dụ giữ nguyên cụm `"not good"`).
* **Lemmatization**: Sử dụng `WordNetLemmatizer` kết hợp bộ nhớ đệm (in-memory cache) để đưa từ biến thể về dạng gốc từ điển (`running` $\rightarrow$ `run`, `movies` $\rightarrow$ `movie`).

### 2. Feature Extraction (`TfidfVectorizer`)
Chuyển đổi văn bản thành không gian vector 10,000 chiều với công thức TF-IDF chuẩn hóa L2:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left( \log\frac{1 + |D|}{1 + \text{df}(t)} + 1 \right)$$
* Sử dụng `ngram_range=(1, 2)` và `sublinear_tf=True` giúp mô hình nắm bắt được cả từ đơn lẫn cụm 2 từ mang sắc thái cảm xúc rõ rệt như `"masterpiece"`, `"waste time"`, `"not bad"`.

### 3. Classification Model (`LogisticRegression`)
Tối ưu hóa siêu phẳng phân tách tuyến tính và ánh xạ điểm số logit qua hàm Sigmoid để tính xác suất thuộc nhãn Positive:
$$z = \sum_{i=1}^V w_i x_i + b \quad \longrightarrow \quad P(\text{Positive}|\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

---

## 🚀 Quickstart Guide / Hướng dẫn Cài đặt & Chạy

### 1. Cài đặt thư viện phụ thuộc
Mở Terminal tại thư mục gốc của dự án và chạy:
```bash
pip install -r requirements.txt
```

### 2. Huấn luyện mô hình
Chạy script huấn luyện để tiền xử lý dữ liệu, vector hóa TF-IDF, huấn luyện Logistic Regression và xuất các file kết quả vào thư mục `models/`:
```bash
python src/train.py
```

### 3. Khởi chạy Giao diện Web (Streamlit)
```bash
streamlit run app.py
```
Sau khi chạy lệnh, mở trình duyệt tại địa chỉ `http://localhost:8501`.

---

## 🌟 Streamlit Web App Features

1. **Live Inference & Pipeline Inspector**: Nhập review bất kỳ hoặc chọn 4 mẫu có sẵn; xem nhãn dự đoán (`POSITIVE` / `NEGATIVE`), thanh đo xác suất và kiểm tra chi tiết 4 bước biến đổi dữ liệu (từ văn bản thô $\rightarrow$ làm sạch $\rightarrow$ trọng số TF-IDF $\rightarrow$ đóng góp từng từ $w_i \times x_i$).
2. **Model Evaluation & Top Features**: Hiển thị các chỉ số đánh giá (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`), ma trận nhầm lẫn (Confusion Matrix) và biểu đồ Top 15 từ khóa tích cực / tiêu cực nhất.
3. **NLP Math & Foundations**: Trình bày hệ thống công thức toán học đằng sau Vector Space Model, ma trận thưa (Sparsity > 99%), TF-IDF và Logistic Regression.