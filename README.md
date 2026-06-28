# sachinky01BurnoutPrediction
ML-powered web app that predicts student burnout risk across 20 lifestyle, mental health and academic indicators — built with Scikit-learn and Streamlit.

# 🧠 Student Burnout Risk Predictor

A machine learning web app that predicts student burnout risk 
based on lifestyle, mental health, and academic factors.

Built with Python, Scikit-learn, and Streamlit.

---

## 🚀 Live Demo
<!-- Add this after you deploy on Streamlit Cloud -->
[Click here to try the app](#)

---

## 📊 Features
- 20 input features across 5 categories
- Random Forest classifier trained on student stress data
- Real-time prediction with confidence score
- Dark themed responsive UI

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | Model training |
| Pandas / Numpy | Data processing |
| Joblib | Model serialization |
| Streamlit | Web frontend |

---

## ⚙️ Run Locally

1. Clone the repo
```bash
   git clone https://github.com/YOUR_USERNAME/burnout-predictor.git
   cd burnout-predictor
```

2. Install dependencies
```bash
   pip install -r requirements.txt
```

3. Run the app
```bash
   streamlit run app.py
```

---

## 📁 Project Structure
burnout-predictor/
├── app.py                 # Streamlit frontend
├── Model.ipynb            # Training notebook
├── stress_data.csv        # Dataset
├── burnout_model.pkl      # Trained model
├── scaler.pkl             # Feature scaler
├── label_encoder.pkl      # Label encoder
├── feature_names.pkl      # Feature names list
├── requirements.txt       # Dependencies
└── README.md              # This file

---

## 👨‍💻 Author
Sachin Kumar Yadav — B.Tech Student
