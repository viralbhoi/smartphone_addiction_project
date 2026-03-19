# 📱 Smartphone Addiction Predictor

A full-stack Machine Learning application that analyzes user habits and
predicts the probability of smartphone addiction. Built with a
high-performance **FastAPI backend**, a **Scikit-Learn Random Forest
model**, and a responsive **HTML + TailwindCSS frontend**.

---

## ✨ Features

- **Real-time ML Predictions:** Predicts addiction probability based
  on screen time, sleep hours, app usage and behavioral metrics.
- **End-to-End Pipeline:** Includes feature engineering, model
  training, serialization, and live inference.
- **Integrated Dashboard:** Displays dataset-driven usage statistics.
- **Full-Stack Deployment:** FastAPI serves both API endpoints and
  frontend UI.
- **Model Performance:** Achieves **\~92.4% test accuracy**.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Backend:** FastAPI, Uvicorn
- **Machine Learning:** Scikit-Learn, Pandas, Joblib
- **Frontend:** HTML5, Vanilla JavaScript, TailwindCSS

---

## 📂 Project Structure

smartphone_addiction_project/

```bash
data/ → Dataset CSV\
models/ → Serialized ML model (.pkl)\
    src/
        train.py → Training + feature engineering\
    src/
        main.py → FastAPI server\
static/index.html → Frontend UI\
requirements.txt\
README.md
```

---

## 🚀 How to Run Locally

### 1. Clone Repository

```bash
git clone https://github.com/viralbhoi/smartphone-addiction-predictor.git\

cd smartphone-addiction-predictor
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate:

Windows

```bash
venv\Scripts\activate
```

Mac/Linux

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train Model

```bash
python src/train.py
```

### 5. Start Server

```bash
python -m uvicorn src.main:app --reload
```

### 6. Open Application

http://127.0.0.1:8000

---

## 👨‍💻 Author

**Viral Bhoi**\
ICPC Regionalist • Backend & ML Enthusiast
