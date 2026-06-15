# Phishing Email Detection Using Hybrid Machine Learning Algorithms

## Overview

This project presents a real-time phishing email detection system that uses a hybrid machine learning approach to classify emails as either phishing or legitimate.

The solution combines Random Forest and Naive Bayes classifiers using a soft-voting ensemble model to improve detection performance while reducing false positives.

To protect user privacy, the system does not connect to Gmail, Outlook, or any email provider. Instead, users can manually submit email content through a secure web interface for analysis.  [oai_citation:0‡Phishing Email Detection Using Hybrid ML Algorithms Report.docx](sediment://file_000000005164720cacab1a1909e226b8)

---

## Problem Statement

Phishing remains one of the most common cybersecurity threats. Traditional rule-based filtering systems often struggle to detect modern phishing attacks due to constantly evolving attacker techniques.

Common challenges include:

- Evolving phishing tactics
- Fake sender identities
- Malicious URLs
- False positives in traditional filters
- Increasing complexity of phishing emails

The project aims to provide a privacy-focused and intelligent detection solution.  [oai_citation:1‡Phishing Email Detection Using Hybrid ML Algorithms Report.docx](sediment://file_000000005164720cacab1a1909e226b8)

---

## Project Objectives

- Collect and preprocess phishing and legitimate email datasets
- Extract email content, sender, and URL features
- Train and evaluate a hybrid machine learning model
- Improve phishing detection accuracy
- Develop a secure web-based interface for real-time analysis 

---

## Technologies Used

### Programming & ML
- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib

### Machine Learning
- Random Forest
- Naive Bayes
- Soft Voting Ensemble

### NLP & Feature Engineering
- TF-IDF Vectorization
- Text Preprocessing
- Feature Extraction

### Deployment
- Streamlit
- Flask



---

## Methodology

1. Dataset Collection
2. Data Cleaning & Preprocessing
3. Feature Extraction
4. TF-IDF Vectorization
5. Model Training
6. Hybrid Ensemble Integration
7. Model Evaluation
8. Web Application Deployment



---

## System Features

- Real-time phishing detection
- Hybrid machine learning architecture
- Privacy-preserving design
- Secure web interface
- User authentication and login
- Confidence score generation
- Phishing probability prediction



---

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---------|---------|---------|---------|---------|
| Random Forest | 85.26% | 87.13% | 84.16% | 85.62% |
| Naive Bayes | 49.34% | 66.04% | 5.30% | 9.82% |
| Hybrid Model | 83.52% | 92.78% | 74.16% | 82.43% |

The hybrid model achieved the highest precision (92.78%), making it effective in reducing false positives and improving real-world phishing detection reliability. 

---

## Future Improvements

- Integration with enterprise email systems
- Advanced NLP models (BERT, RoBERTa)
- Cloud deployment
- Automated model retraining
- Multilingual phishing detection

 [oai_citation:2‡Phishing Email Detection Using Hybrid ML Algorithms Report.docx](sediment://file_000000005164720cacab1a1909e226b8)

---

## Author

**Al Baljaa Hamed Al Abri**

Cybersecurity Graduate | Entry-Level SOC Analyst | Threat Detection & Phishing Analysis
