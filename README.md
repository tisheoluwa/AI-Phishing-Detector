# 🛡️ Phishing Detection Using Natural Language Processing

An intelligent phishing detection system that applies Natural Language Processing (NLP) and a fine-tuned DistilBERT transformer model to classify phishing emails, messages, and URLs. The project combines cybersecurity principles, machine learning, and an interactive Streamlit web application to provide accurate phishing detection and visual analytics.

---

# 📖 Project Overview

Phishing attacks remain one of the most common and damaging forms of cybercrime, targeting individuals and organisations through deceptive emails, messages, and malicious URLs. Traditional rule-based detection techniques often struggle to identify newly emerging phishing attacks because they rely on predefined signatures and manually engineered rules.

This project investigates the application of Natural Language Processing (NLP) and transformer-based language models to improve phishing detection. A fine-tuned DistilBERT model was developed and integrated into a Streamlit web application that enables users to analyse phishing content through both individual and batch prediction while providing dashboards for users and administrators.

---

# 🚀 Features

## 🛡️ Manual Prediction

- Analyse individual emails, messages, or URLs
- Phishing or Legitimate prediction
- Confidence score
- Phishing risk level
- Prediction probabilities
- Natural language explanation

---

## 📄 Batch Prediction

Upload:

- TXT files
- CSV datasets

The application automatically analyses every record and provides downloadable prediction results.

---

## 📈 User Dashboard

- Prediction history
- Summary statistics
- Prediction distribution
- Confidence distribution
- Search prediction history
- Download personal prediction logs

---

## 🛠 Administrator Dashboard

- System-wide statistics
- User activity monitoring
- Prediction analytics
- Phishing risk distribution
- Download complete prediction logs

---

## 📉 Model Evaluation

Displays:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix
- ROC Curve
- Precision–Recall Curve

---

# 🧠 Phishing Detection Model

**Model**

- DistilBERT (`distilbert-base-uncased`)

**Frameworks**

- Hugging Face Transformers
- PyTorch

**Classification Task**

- Binary Text Classification

**Classes**

- Legitimate
- Phishing

The DistilBERT model was fine-tuned using a labelled phishing dataset consisting of approximately 16,000 phishing and legitimate text samples.

---

# 📂 Project Structure

```
Corpus/

│
├── app/
│   ├── streamlitapp.py
│   ├── predictor.py
│   ├── dashboard.py
│   ├── logger.py
│   ├── config.py
│   ├── requirements.txt
│   │
│   ├── assets/
│   │     └── styles.css
│   │
│   ├── evaluation/
│   │     ├── metrics.json
│   │     ├── Classification_Report.txt
│   │     ├── confusion_matrix.png
│   │     ├── roc_curve.png
│   │     └── precision_recall_curve.png
│   │
│   ├── logs/
│
├── phishing_bert_model/
│
├── Training_model.py
│
└── README.md
```

---

# 🌐 Live Application

**GitHub Repository**

https://github.com/tisheoluwa/AI-Phishing-Detector

**Live Streamlit Application**

https://ai-phishing-detector-bytishe.streamlit.app/

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/tisheoluwa/AI-Phishing-Detector.git
```

Navigate to the project directory

```bash
cd AI-Phishing-Detector
```

Install the required packages

```bash
pip install -r app/requirements.txt
```

Run the application

```bash
streamlit run app/streamlitapp.py
```

---

# 📦 Python Dependencies

- Streamlit
- Transformers
- PyTorch
- Pandas
- NumPy
- Plotly
- Scikit-learn
- Matplotlib
- Seaborn

Install all dependencies using:

```bash
pip install -r app/requirements.txt
```

---

# 📊 Model Performance

The fine-tuned DistilBERT model achieved excellent classification performance during evaluation.

The application includes a dedicated **Model Evaluation** page displaying:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix
- ROC Curve
- Precision–Recall Curve

Refer to the application's **Model Evaluation** page for the complete evaluation results.

---

# 🖥️ Application Modules

The system includes:

- Manual Phishing Analysis
- TXT Batch Analysis
- CSV Batch Analysis
- User Dashboard
- Administrator Dashboard
- Model Evaluation

---

# 🔐 Security Features

- User prediction logging
- Administrator authentication
- Confidence-based phishing risk assessment
- Batch prediction support
- Downloadable prediction logs
- Prediction history management

---

# ♿ Accessibility

The application incorporates accessibility and usability improvements including:

- Responsive interface
- Accessible colour palette
- High-contrast visualisations
- Consistent navigation
- Clear labels and validation messages
- Keyboard-friendly interaction
- User-friendly dashboards

---

# 🎓 Academic Context

This project was developed as part of an **MSc in Cyber Security**.

The research investigates the application of Natural Language Processing and transformer-based language models for phishing detection while demonstrating their deployment within an interactive cybersecurity application.

---

# 📚 Technologies Used

- Python
- Streamlit
- Natural Language Processing (NLP)
- Hugging Face Transformers
- DistilBERT
- PyTorch
- Pandas
- Scikit-learn
- Plotly
- Matplotlib
- Seaborn

---

# 👨‍💻 Author

**RO293**

MSc Cyber Security

**Project Title**

*Phishing Detection Using Natural Language Processing*

---

# 📄 Licence

This project was developed for academic research and educational purposes.