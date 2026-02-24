🍷 Wine Classification using KNN with Bagging (Ensemble Learning)
📌 Overview

This project builds an end-to-end machine learning pipeline to classify wine samples into three classes based on their physicochemical properties. The solution applies robust preprocessing, feature scaling, and both a baseline K-Nearest Neighbors (KNN) model and an ensemble Bagging classifier to achieve strong multi-class classification performance.

The project demonstrates practical ML workflow: EDA → preprocessing → modeling → evaluation → comparison.

🧠 Problem Statement

Given a set of numerical features describing wine composition (e.g., alcohol content, acidity, phenols, color intensity), the goal is to predict the wine class (1, 2, or 3). This is a supervised multi-class classification problem.

📊 Dataset

Dataset: Wine dataset

Target Variable: class (3 classes)

Features: All numerical (Alcohol, Malic acid, Ash, Magnesium, Flavanoids, Proanthocyanins, Color intensity, Hue, Proline, etc.)

🔍 Exploratory Data Analysis (EDA)

Checked data types and basic statistics

Visualized feature distributions

Identified mild class imbalance (no severe skew)

Inspected skewness in selected features

Verified correlations among numerical features

🧹 Data Preprocessing
✔️ Outlier Handling

Applied distribution-aware outlier treatment:

IQR-based median replacement for skewed features

3-sigma rule for near-normal features

✔️ Feature Scaling

Applied StandardScaler to normalize feature ranges

This step was critical for distance-based models like KNN

✔️ Train-Test Split

Split data into training and testing sets (75/25)

🤖 Models Used
1️⃣ Baseline Model – KNN (K-Nearest Neighbors)

Distance-based classifier

Trained on standardized features

Served as a strong baseline model

2️⃣ Ensemble Model – Bagging with KNN

Applied BaggingClassifier with KNN as the base estimator

Trained multiple KNN models on bootstrapped samples

Aggregated predictions to reduce variance and improve stability

📈 Evaluation Metrics

Accuracy

Precision, Recall, F1-score (per class)

Weighted F1-score for overall performance

🏆 Results
Model	Accuracy	Weighted F1
KNN (Scaled)	~93%	~0.93
Bagged KNN	~96%	~0.96
✅ Key Observations

Feature scaling significantly improved KNN performance.

Bagging improved generalization and reduced variance.

The ensemble model achieved balanced class-wise performance with strong recall across all classes.

🧾 Final Conclusion

The final ensemble model (Bagged KNN) achieved approximately 95–96% accuracy with a weighted F1-score of ~0.96, demonstrating robust and balanced multi-class classification performance on the Wine dataset. Proper preprocessing (outlier handling and feature scaling) and the application of ensemble learning significantly improved model stability and generalization. This project highlights the importance of combining sound data preprocessing with suitable model selection for classical machine learning problems.

🛠️ Tech Stack

Language: Python

Libraries: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

Environment: Jupyter Notebook

🚀 How to Run
# 1. Clone the repository
git clone https://github.com/nishantab95/wine-knn-bagging-ml-project.git

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook
jupyter notebook
📌 Future Improvements

Try additional models (SVM, Random Forest, XGBoost)

Perform hyperparameter tuning with GridSearchCV

Add cross-validation for more robust evaluation

Deploy the model using FastAPI or Flask

🙌 Acknowledgements

UCI Machine Learning Repository – Wine Dataset

Scikit-learn documentation and examples

📬 Contact

Nishant A. Bilagi
GitHub: https://github.com/nishantab95

LinkedIn: www.linkedin.com/in/nishant-bilagi-2833851bb
