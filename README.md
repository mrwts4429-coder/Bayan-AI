# 💠 Bayan AI — Arabic News Classification & Abstractive Summarization

## 📌 Project Overview

**Bayan AI** is a college team project in Natural Language Processing (NLP), designed to analyze Arabic news articles through an end-to-end pipeline for text preprocessing, multi-class topic classification, and abstractive text summarization.

The project combines Arabic NLP techniques with an interactive Gradio web interface, allowing users to test the system and generate concise summaries of Arabic news articles.

## 🎯 Project Objectives

* Process and normalize Arabic news text.
* Classify news articles into different topics.
* Generate fluent abstractive summaries for long Arabic articles.
* Evaluate summarization quality using ROUGE metrics.
* Provide an interactive interface for testing the system.

## 🚀 Key Features

* **Arabic Text Preprocessing:** Normalization, diacritics removal, tokenization improvements, and custom news-specific stopword filtering.
* **Multi-Class Topic Classification:** Automatically categorizes Arabic news articles.
* **Abstractive Summarization:** Uses the **AraBART** architecture to generate concise, context-aware summaries.
* **Arabic ROUGE Evaluation:** Customized ROUGE-1, ROUGE-2, and ROUGE-L evaluation with a space-based tokenizer.
* **Interactive Web Interface:** A Gradio-based dashboard for live testing and demonstration.

## 🛠️ Tech Stack

* **Language:** Python
* **NLP:** Hugging Face Transformers, NLTK
* **Machine Learning & Data:** Scikit-learn, Pandas, NumPy
* **Summarization Model:** AraBART
* **Evaluation:** ROUGE-Score
* **Interface:** Gradio

## 📁 Repository Structure

```text
├── cleaning.py            # Arabic text preprocessing and normalization
├── Final.py               # Model inference, Gradio interface, and ROUGE evaluation
├── arabic_news_small.csv  # Raw dataset sample
└── cleaned4_news.csv      # Preprocessed dataset
```

## 👩‍💻 My Role

**Project Founder | Team Leader | Abstractive Summarization Lead**

I proposed the original idea for **Bayan AI** and led the team throughout the project.

My main technical responsibility was the **Abstractive Text Summarization** component.

My contribution included:

* Designing the summarization part of the project.
* Working with the **AraBART** architecture for Arabic abstractive summarization.
* Generating concise, context-aware summaries from longer Arabic news articles.
* Evaluating summarization performance using **ROUGE-1, ROUGE-2, and ROUGE-L**.
* Contributing to the integration of the summarization component into the overall system.
* Coordinating the team's work as the **Team Leader**.

## 📊 Summarization Evaluation

The abstractive summarization component achieved the following ROUGE scores:

| Metric  |  Score |
| ------- | -----: |
| ROUGE-1 | 50.20% |
| ROUGE-2 | 47.33% |
| ROUGE-L | 49.49% |

## 👥 Team Project

Bayan AI was developed collaboratively as a **college team project**.

The project was divided among team members, with different members contributing to preprocessing, classification, summarization, evaluation, and system development.

My role covered the **project idea, team leadership, and abstractive summarization component**.

## 🚀 Future Improvements

Possible future improvements include:

* Improving Arabic summarization quality.
* Experimenting with additional Arabic language models.
* Expanding the news dataset.
* Improving classification performance.
* Enhancing the Gradio interface.
* Supporting additional Arabic news domains.

## 📚 Course Project

**Bayan AI — Arabic NLP College Team Project**
