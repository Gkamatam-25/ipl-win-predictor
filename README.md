# 🏏 IPL Match Win Predictor

A machine learning application that predicts IPL match win probability
based on real-time match situation during the second innings.

## 🎯 What it does

- Predicts win probability for the chasing team at any point in the 2nd innings
- Uses historical IPL data from 2008–2020 (750+ matches)
- Interactive dashboard with run rate analysis and resource tracking
- Real-time verdict on match situation

## 🛠️ Tech Stack

- **Python** — core language
- **scikit-learn** — Random Forest / Gradient Boosting / Logistic Regression
- **Streamlit** — interactive web app
- **Plotly** — dynamic visualizations
- **Pandas / NumPy** — data processing

## 📊 Model Performance

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~72% |
| Random Forest | ~78% |
| Gradient Boosting | ~80% |

Best model selected automatically during training.

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/gkamatam-25/ipl-win-predictor.git
cd ipl-win-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add data
Download IPL dataset from Kaggle and place in `data/` folder:
- `data/matches.csv`
- `data/deliveries.csv`

### 4. Train the model
```bash
python train_model.py
```

### 5. Run the app
```bash
streamlit run app.py
```

## 📁 Project Structure