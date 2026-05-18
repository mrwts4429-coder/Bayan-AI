# 💠 Arabic News Classification & Abstractive Summarization System (Bayan AI)

An advanced Natural Language Processing (NLP) framework designed for automated analysis of Arabic news articles. The project features a complete end-to-end pipeline that includes robust data preprocessing, multi-class topic classification, and fluent text summarization, all accessible through an interactive web interface.

---

## 🚀 Key Features

- **Advanced Arabic Preprocessing (`cleaning.py`):** A dedicated pipeline for normalizing Arabic text, removing diacritics, fixing tokenization issues, and filtering out custom news-specific stopwords.
- **Multi-Class Topic Classification:** Automated sorting of text articles into their respective news categories using machine learning techniques.
- **Abstractive Text Summarization:** Leverages the **AraBART** architecture to generate fluent, context-aware, and concise summaries of long Arabic articles.
- **Optimized Evaluation Metrics:** Features customized **ROUGE-1, ROUGE-2, and ROUGE-L** scoring with a space-based tokenizer built specifically to handle Arabic text correctly without dropping characters.
- **Interactive Web Interface:** A minimalist, modern dark-themed dashboard powered by **Gradio** for seamless live testing and demonstration.

---

## 🛠️ Tech Stack & Libraries

- **Language:** Python
- **Core NLP Frameworks:** Transformers (Hugging Face), NLTK
- **Machine Learning & Data Tools:** Scikit-Learn, Pandas, NumPy
- **Evaluation:** Rouge-Score (with custom Arabic tokenizer support)
- **User Interface:** Gradio (Modern Dark-Theme Aesthetic)

---

## 📁 Repository Structure

```text
├── cleaning.py            # Data preprocessing & text normalization pipeline
├── Final.py               # Main backend script (Model inference, Gradio UI, ROUGE evaluation)
├── arabic_news_small.csv  # Raw dataset sample
└── cleaned4_news.csv     # Preprocessed and normalized clean dataset
⚡ How to Run the Project
1. Preprocess the Dataset
Run the cleaning script to clean the raw news data and generate the normalized CSV file:

Bash

python cleaning.py
2. Launch the Application & Evaluation
Run the main script to compute the ROUGE metrics on your dataset and spin up the Gradio web dashboard:

Bash

python Final.py
📊 ROUGE Evaluation Results
The abstractive summarization model achieves highly competitive state-of-the-art performance benchmarks on Arabic text matching:

ROUGE-1: 50.20%

ROUGE-2: 47.33%

ROUGE-L: 49.49%
