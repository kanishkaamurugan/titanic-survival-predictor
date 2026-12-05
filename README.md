# 🚢 Titanic Survival Prediction – Interactive ML Web App

An interactive Machine Learning web application that predicts the estimated survival probability of Titanic passengers using a Decision Tree Classifier.

Built using Python, Scikit-Learn and Streamlit, this application allows users to enter passenger details and receive real-time predictions through a user-friendly interface.

## 🌐 Live Demo

🚀 **https://kani-titanic-survival-predictor.streamlit.app/**

> Replace `YOUR-APP-NAME` with your actual Streamlit Community Cloud app URL after deployment.

## 📌 Project Overview

This project converts a trained Machine Learning model into an interactive web application.

Users can enter passenger information such as passenger class, gender, age and ticket fare to predict whether a passenger is likely to survive.

## ✨ Features

- Interactive passenger information form.
- Passenger class selection.
- Gender selection.
- Age and ticket fare sliders.
- Real-time survival prediction.
- Estimated survival probability.
- Attractive and responsive user interface.
- Model loading using Joblib.
- Machine Learning prediction using a Decision Tree Classifier.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| Scikit-Learn | Machine Learning |
| Streamlit | Web application |
| Joblib | Model serialization |
| HTML & CSS | UI styling |

## 📊 Machine Learning Model

**Algorithm:** Decision Tree Classifier

**Dataset:** Titanic Passenger Dataset

**Input Features:**
- Passenger Class (Pclass)
- Gender (Sex)
- Age
- Fare

**Model Performance:**

| Metric | Result |
|---|---:|
| Baseline Accuracy | 59.4% |
| Decision Tree Accuracy | 69.2% |

## 📂 Project Structure

```text
Titanic_Survival_Prediction_App/
│
├── app.py
├── model.joblib
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR-GITHUB-REPOSITORY-URL
```

### 2. Navigate to the Project Folder

```bash
cd titanic-survival-predictor
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Open in Browser

```text
http://localhost:8501
```

## 🔍 How It Works

1. The user enters passenger details.
2. The application collects the input features.
3. The saved Decision Tree model is loaded using Joblib.
4. The model processes the passenger information.
5. The application displays the predicted survival class and estimated survival probability.

## 📸 Application Screenshots

Add your application screenshots here.

- Home Page
- Passenger Input Section
- Prediction Result
- Survival Probability Display

## 🚀 Deployment

The application is deployed using **Streamlit Community Cloud** and hosted through a GitHub repository.

**Live Application:**https://kani-titanic-survival-predictor.streamlit.app/

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Deploying Machine Learning models.
- Building interactive web applications.
- Integrating Python models with Streamlit.
- Loading trained models using Joblib.
- Creating interactive prediction interfaces.
- Deploying applications using GitHub and Streamlit Community Cloud.

## ⚠️ Disclaimer

This application is developed for educational purposes using historical Titanic passenger data. Predictions are model estimates and are not guaranteed to represent actual outcomes.

## 👩‍💻 Author

**KANISHKAA M R**

 Artificial Intelligence & Data Science Student

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!
