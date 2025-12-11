📈 Stock Trend Predictor — Streamlit + Machine Learning + Docker
A simple and interactive Stock Trend Prediction Web App built using Streamlit, scikit-learn, yfinance, and Docker.
This app predicts whether a stock’s closing price will move Up or Down using a trained RandomForest model saved as a Joblib file.

🚀 Features
-- Fetch real-time stock data using yfinance
-- Predict stock trend using a trained RandomForestClassifier
-- Model stored and loaded from INFY.NS_rf_model.joblib
--Clean Streamlit UI for user interaction
-- Fully Dockerized for easy deployment
-- Fast prediction + real-time charts

🗂️ Project Structure
STOCK_TREN_PREDICTOR/
├── app.py                 # Streamlit app (UI + predictions)
├── model.py               # Model logic (load, preprocess)
├── requirements.txt       # Dependencies
├── Dockerfile             # For containerizing the app
├── .dockerignore          # Ignore files in Docker build
├── INFY.NS_rf_model.joblib# Saved RandomForest model
└── README.md              # Project documentation

🧠 How It Works
--User enters a stock ticker (e.g., INFY, AAPL, TSLA)
--App fetches historical data using yfinance
--Data is cleaned + processed
--Pre-trained RandomForest model makes the prediction
--Result + charts are shown on Streamlit UI


🛠️ Installation (Local Machine)
1. Clone the repository
git clone https://github.com/your-username/STOCK_TREN_PREDICTOR.git
cd STOCK_TREND_PREDICTOR

2. Install dependencies
pip install -r requirements.txt

3. Run the app
streamlit run app.py


🐳 Running with Docker
1. Build the Docker image
docker build -t stock-app .

2. Run the container
docker run -p 8501:8501 stock-app
Now open:
👉 http://localhost:8501


## 📸 Screenshots

![App Screenshot](screenshots/ui.png)

👩‍💻 Author
Rakshi — CSE Undergrad | ML + Web Dev
Passionate about combining ML + UI to create interactive tools