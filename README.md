# Semantic-Plagiarism-Detector-Web-App

# 🔍 Plagiarism Detection Web App

## 📝 Tagline  
A Web-Based Plagiarism Checker Using TF-IDF and SBERT

## 📌 Description  
This is a full-stack web application designed to detect plagiarism in uploaded documents. It uses both traditional **cosine similarity** (TF-IDF) and **semantic similarity** (SBERT) to give a comprehensive similarity score. The application supports **user registration and login**, **upload history tracking**, and presents results with clear formatting and visual stats.

---

## 💡 Features
- User Authentication (Register, Login, Logout)
- Upload and compare multiple documents
- Cosine Similarity using TF-IDF
- Semantic Similarity using Sentence-BERT (SBERT)
- Smart average score calculation based on top similarity matches
- Personalized dashboard showing upload history and similarity stats
- Downloadable result reports
- SQLite + SQLAlchemy database management

---

## 🔧 Technologies Used
- **Backend:** Flask (Python), SQLAlchemy
- **Frontend:** HTML, CSS, Bootstrap, JavaScript, jQuery
- **Machine Learning Models:** TF-IDF (Scikit-learn), SBERT (sentence-transformers)
- **Database:** SQLite
- **Authentication:** Flask-Login

---

## 🚀 Project Goal
To build a user-friendly and intelligent system that helps students and researchers identify and avoid plagiarism in academic or technical content. The project encourages responsible writing and provides transparency in text similarity evaluation.

---

## 📁 Setup Instructions
1. Clone the repo  
   ```bash
   git clone https://github.com/your-username/plagiarism-detector.git
   cd plagiarism-detector

   Create a virtual environment
2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install requirements

3.Install requirements
pip install -r requirements.txt
Run the app

4.Run the app
python app.py

Developed By
Vyankatesh Anil Revanwar

