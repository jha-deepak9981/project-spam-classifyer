# Email Spam Classifier — Module 5

A Streamlit app that uses **Gemini** (`gemini-pro-latest`) to classify emails as spam or legitimate, and connects every prediction to core **Module 5 Machine Learning** concepts (binary classification, precision, recall, F1, confusion matrix).

---

## Features

- **Single email classifier** — paste any email, get a verdict, confidence score, flagged words, and an ML concept connection
- **Batch test + metrics** — runs 8 labelled test emails through Gemini and calculates real precision, recall, F1, and a confusion matrix
- **ML concepts Q&A** — ask Gemini to explain any Module 5 concept using spam classification as the example

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your Gemini API key

**Local development** — create a `.env` file in this folder:

```
GEMINI_API_KEY=AIzaSy...
```

**Streamlit Cloud** — add the key under **Settings → Secrets**:

```toml
GEMINI_API_KEY = "AIzaSy..."
```

### 3. Run

```bash
streamlit run spam_classifier_gemini.py
```

---

## Project structure

```
project-spam-classifyer/
├── spam_classifier_gemini.py   # main app
├── requirements.txt
├── .env                        # local only — do not commit
└── README.md
```

---

## ML concepts covered

| Concept | Where you see it |
|---|---|
| Binary classification | Every single-email verdict (SPAM / LEGITIMATE) |
| Confidence / probability | The 0–100% confidence score |
| Precision | Batch metrics tab — how many flagged emails were truly spam |
| Recall | Batch metrics tab — how many actual spam emails were caught |
| F1 score | Harmonic mean of precision and recall |
| Confusion matrix | TP / FP / FN / TN breakdown in the batch tab |
| Feature extraction | Gemini's `suspicious_words` output mirrors TF-IDF flagging |
