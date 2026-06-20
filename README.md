# Medical Insurance Cost Prediction Project

This project aims to predict the medical insurance costs for individuals based on various health and demographic factors. It employs a **Linear Regression** model to estimate charges, providing insights into key cost drivers such as smoking status and body mass index (BMI).

## 📊 Dataset Overview

The dataset used is `insurance.csv`, which contains **1,338 records** of beneficiaries.

*   **Size**: 1338 rows, 7 columns.
*   **Target Variable**: `charges` (INDIVIDUAL medical costs billed by health insurance).

### Features
1.  **age**: Age of primary beneficiary.
2.  **sex**: Insurance contractor gender, female/male.
3.  **bmi**: Body mass index (ideal range 18.5 to 24.9).
4.  **children**: Number of children covered by health insurance / Number of dependents.
5.  **smoker**: Smoking status (yes/no).
6.  **region**: The beneficiary's residential area in the US (northeast, southeast, southwest, northwest).

## 🛠️ Project Structure

*   **`Medical_Insurance_Cost_Prediction.py`**: The complete Python script covering data analysis, preprocessing, model training, evaluation, and prediction.
*   **`insurance.csv`**: The dataset used for training the model.

## 🚀 Technologies Used

*   **Python**: Core language.
*   **Pandas**: For data manipulation and CSV loading.
*   **NumPy**: For numerical operations.
*   **Matplotlib & Seaborn**: For creating visualizations (distribution plots, count plots, regression plots).
*   **Scikit-Learn**: For the Linear Regression model, splitting data, and calculating performance metrics (R², MSE).

## 💻 Installation & Usage

1.  **Environment Setup**:
    Ensure Python is installed. You can install dependencies using the root `requirements.txt` or individually:
    ```bash
    pip install numpy pandas matplotlib seaborn scikit-learn
    ```

2.  **Run the Analysis**:
    Navigate to the `medicine` directory and run the script:
    ```bash
    python Medical_Insurance_Cost_Prediction.py
    ```

## 📈 Methodology

The project follows these steps:

1.  **Data Exploration**:
    *   Inspecting data types and checking for null values.
    *   Visualizing distributions of age, BMI, and charges using `sns.displot`.
    *    analyzing categorical data (sex, smoker, region) using `sns.countplot`.

2.  **Preprocessing**:
    *   **Encoding**: Converting categorical variables into numerical format for Linear Regression:
        *   `sex`: male=1, female=0
        *   `smoker`: yes=1, no=0
        *   `region`: Encoded as 0-3.

3.  **Model Training**:
    *   Splitting data into **Training (80%)** and **Testing (20%)** sets.
    *   Training a **Linear Regression** model to find the relationship between features and insurance charges.

4.  **Evaluation**:
    *   **R² Score**: Measures how well the model fits the data (on both train and test sets).
    *   **Visual Check**: Plotting Actual vs. Predicted values to visually assess model accuracy.

5.  **Prediction**:
    *   The script demonstrates how to predict the cost for a single individual from the test set.

## 🏥 Significance

Understanding the factors that contribute to higher insurance premiums is valuable for both consumers and insurers. This model highlights how lifestyle choices (like smoking) and health metrics (like BMI) significantly impact financial liability in healthcare.
