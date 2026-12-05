🏡 EstateIQ – House Price Prediction

📌 Project Overview

EstateIQ is a Machine Learning-based House Price Prediction project that predicts the estimated selling price of a house based on different property features.

The project uses the Ames Housing Dataset and applies data analysis, data preprocessing, machine learning algorithms, and model evaluation techniques to predict house prices.

A user-friendly Streamlit web application is developed to allow users to enter house details and get an estimated house price.

🎯 Project Objectives

- Analyze housing data to understand important factors affecting house prices.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and preprocess numerical and categorical features.
- Train and compare multiple Machine Learning models.
- Select a suitable model for house price prediction.
- Develop an interactive Streamlit web application.

📂 Dataset Description

The project uses the Ames Housing Dataset.

- Total Records: 1,460
- Total Original Columns: 81
- Target Variable: "SalePrice"
- Input Features: 79 (after removing the "Id" column and separating the target variable)

Important Features

- OverallQual
- GrLivArea
- LotArea
- BedroomAbvGr
- FullBath
- GarageCars
- TotalBsmtSF
- YearBuilt
- Neighborhood

🛠️ Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Plotly

🔍 Project Workflow

1. Business Understanding
2. Data Collection and Data Understanding
3. Exploratory Data Analysis (EDA)
4. Data Cleaning and Preprocessing
5. Feature Engineering and Encoding
6. Model Training
7. Model Evaluation
8. Hyperparameter Tuning using GridSearchCV
9. Model Saving using Joblib
10. Streamlit Web Application Development

🤖 Machine Learning Models Used

The following regression algorithms were implemented:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

📊 Model Performance

The following results were obtained during baseline model evaluation:

Model| MAE| RMSE| R² Score
Gradient Boosting| 17,471.56| 28,418.16| 0.89
Random Forest| 17,760.91| 29,310.36| 0.89
Decision Tree| 28,288.45| 43,754.29| 0.75
Linear Regression| 21,100.87| 65,324.87| 0.44

Gradient Boosting Regressor achieved the lowest MAE and RMSE among the baseline models.

After hyperparameter tuning using GridSearchCV, the Gradient Boosting model achieved:

- MAE: 17,886.89
- RMSE: 28,952.17
- R² Score: 0.8907

🌐 Streamlit Web Application

The project includes an interactive Streamlit frontend called EstateIQ.

Application Features

- User-friendly interface
- House property details input
- Neighborhood selection
- Estimated house price prediction
- Model performance information
- Feature importance visualization

📁 Project Structure

House-Price-Prediction/
│
├── app.py
├── house price prediction.ipynb
├── house_price_prediction_bundle.pkl
├── requirements.txt
├── README.md
└── data.csv

⚙️ Installation and Setup

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_LINK

Step 2: Open the Project Folder

cd House-Price-Prediction

Step 3: Install Required Libraries

pip install -r requirements.txt

Step 4: Run the Streamlit Application

streamlit run app.py

The application will open in your browser.

🚀 Deployment

The Streamlit application can be deployed using Streamlit Community Cloud by connecting the GitHub repository.

📌 Conclusion

This project demonstrates how Machine Learning techniques can be used to estimate house prices based on different property characteristics.

After comparing multiple regression models, Gradient Boosting Regressor was selected as the best-performing baseline model based on MAE and RMSE.

The project also provides an interactive Streamlit application that allows users to enter property details and receive estimated house prices.



