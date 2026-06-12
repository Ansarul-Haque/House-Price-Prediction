# House Price Prediction 🏠

A simple Machine Learning project to predict house prices based on features like `area`, `bedrooms`, and `bathrooms`.
This project demonstrates data preprocessing, regression modeling, and visualization using Python.

---

## 📊 Project Workflow
1. **Data Loading** → Import housing dataset (CSV format).
2. **Preprocessing** → Handle missing values, select features.
3. **Model Training** → Linear Regression model using scikit-learn.
4. **Evaluation** → Mean Squared Error (MSE) and R² Score.
5. **Visualization** → Scatter plot of actual vs predicted prices.

---

## 🛠 Tech Stack
- **Python**
- **Pandas**
- **Scikit-learn**
- **Matplotlib**
- **Seaborn**

---

## 🚀 How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

---

## Project structure

- `app.py` - root runner for training and visualization
- `src/house_price_prediction/` - package source code
- `data/housing.csv` - example dataset
- `plots/` - generated visualization output
- `tests/` - unit tests
