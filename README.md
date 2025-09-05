# Credit Risk Prediction Model

## 1\. Introduction 📝

This project details the development of a machine learning model to predict credit risk based on the German Credit Risk dataset. The goal is to build a robust and reliable model that can classify loan applicants as either "Good Risk" or "Bad Risk." The entire workflow, from data exploration to model deployment, is implemented using scikit-learn, featuring a full preprocessing and modeling pipeline.

## 2\. The Business Problem 🏦

For any financial institution, accurately assessing the credit risk of a loan applicant is crucial.

  * **A "False Negative"** (approving a loan for a "Bad Risk" applicant) can lead to significant financial loss.
  * **A "False Positive"** (rejecting a loan for a "Good Risk" applicant) results in lost business opportunities.

This model aims to provide a data-driven tool to help decision-makers minimize default rates while maximizing lending opportunities.

## 3\. Data

The project uses the **German Credit Risk (credit-g)** dataset from OpenML. It contains 1000 instances of applicants, each described by 20 features, including both numerical (e.g., `age`, `credit_amount`) and categorical (e.g., `purpose`, `housing`) attributes. The target variable indicates whether an applicant is a "good" or "bad" credit risk.

## 4\. Project Workflow

The project followed a structured, iterative workflow common in professional data science projects.

1.  **Exploratory Data Analysis (EDA):** Investigated the relationships between key features and the target variable.
2.  **Baseline Modeling:** Built an initial `RandomForestClassifier` within a scikit-learn `Pipeline` to establish a baseline performance.
3.  **Structured Feature Engineering:** Used insights from the EDA and baseline model to create new, data-driven features.
4.  **Model Re-evaluation:** Retrained the model with the new features to test for performance improvement.
5.  **Final Model Selection & Deployment:** Chose the final model and saved it for inference on new data.

## 5\. Key Findings from EDA

Analysis of the baseline model's feature importances identified `credit_amount`, `duration`, and `age` as the top three predictors. Visual analysis revealed key patterns:

  * **Age:** Younger applicants (under 30) showed a higher concentration of "Bad Risk."
  * **Credit Amount:** While small loans were common for both groups, larger loan amounts were disproportionately associated with "Bad Risk."
  * **Duration:** "Good Risk" applicants were heavily concentrated in short-term loans (\< 20 months), while "Bad Risk" was more prevalent in medium and long-term loans.

## 6\. Modeling Process & Decisions

The model was built using a `ColumnTransformer` and a `Pipeline` to ensure that all preprocessing steps are consistently applied and to prevent data leakage.

### 6.1 Preprocessing

  * **Numerical Features:** Imputed with `KNNImputer` and scaled with `RobustScaler`.
  * **Categorical Features:** Imputed with the most frequent value and encoded using `OneHotEncoder`.

### 6.2 Key Methodological Decisions

This project made several key decisions to ensure robustness and professionalism, based on the chosen `RandomForestClassifier` model:

  * **Imputation:** Imputers were included in the pipeline as a **defensive design choice**. Even though the training data had no missing values, this ensures the deployed model can handle real-world, imperfect data without failing.
  * **Outlier Treatment:** An explicit outlier removal step was deemed unnecessary. The `RandomForestClassifier` is a tree-based ensemble model, which is inherently robust to outliers.
  * **Feature Selection:** An explicit feature selection step was omitted. The Random Forest algorithm performs implicit feature selection by prioritizing informative features during the tree-building process.

### 6.3 Hyperparameter Tuning

`GridSearchCV` was used to systematically search for the optimal hyperparameters for the `RandomForestClassifier`, using 5-fold cross-validation to ensure the results were stable.

## 7\. Results & Evaluation 📊

### 7.1 Baseline Model

The initial baseline model, using only the original features, achieved a stable performance after hyperparameter tuning.

  * **Test Set Accuracy:** **\~76%**

### 7.2 Feature Engineering Attempt

Based on the EDA findings, a structured feature engineering process was undertaken to create three new features: `age_binned`, `duration_binned`, and a `credit_risk_ratio` (`credit_amount / age`).

The model was retrained and re-tuned with these new features. The final performance was **comparable to the baseline (\~76%)**.

### 7.3 Final Model Selection

The feature engineering process was a valuable analysis, but since it did not yield a significant improvement in accuracy, the **simpler baseline model was selected as the final model.** This decision prioritizes maintainability, speed, and simplicity without sacrificing predictive performance.

## 8\. Conclusion

The selected model achieves a **76% accuracy**. The analysis revealed that the model likely reached a **performance plateau**, limited by the predictive power of the available data. The key takeaway is that future improvements would likely require **data enrichment** (e.g., acquiring new features like detailed income data) rather than further model tuning.

## 9\. How to Use the Model

The final, trained pipeline has been saved to the file `credit_risk_model.joblib`. It can be loaded and used to predict the risk of a new customer as follows:

```python
import pandas as pd
import joblib

# Load the saved model
loaded_model = joblib.load('credit_risk_model.joblib')

# Create a new customer's data as a DataFrame
new_customer = pd.DataFrame([
    # ... fill in all 20 feature values for the new customer ...
])

# Get the prediction and probabilities
prediction = loaded_model.predict(new_customer)
probabilities = loaded_model.predict_proba(new_customer)

# Remember: 'bad' was 0, 'good' was 1
predicted_class = 'good' if prediction[0] == 1 else 'bad'
probability_of_good_risk = probabilities[0][1]

print(f"The model predicts: {predicted_class.upper()} RISK")
print(f"Confidence: {probability_of_good_risk:.2%}")
```