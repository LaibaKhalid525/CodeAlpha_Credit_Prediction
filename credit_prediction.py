import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns



np.random.seed(42)
n = 1000
data = pd.DataFrame({
    'income': np.random.randint(20000, 120000, size=n),
    'debt': np.random.randint(1000, 50000, size=n),
    'credit_score': np.random.randint(300, 850, size=n),
    'payment_history': np.random.rand(n),  # 0 to 1
    'loan_amount': np.random.randint(1000, 40000, size=n),
    'defaults': np.random.randint(0, 5, size=n)
})

# Label: 1 = Creditworthy, 0 = Not
data['creditworthy'] = ((data['credit_score'] > 600) & (data['debt'] / data['income'] < 0.4) & (data['payment_history'] > 0.6)).astype(int)


# 2. Feature Engineering

data['debt_to_income'] = data['debt'] / data['income']
features = ['income', 'debt_to_income', 'credit_score', 'payment_history', 'loan_amount', 'defaults']
X = data[features]
y = data['creditworthy']


# 3. Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scaling

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Model Training & Evaluation


models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier()
}

for name, model in models.items():
    print(f"\n==== {name} ====")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))
    print("ROC-AUC Score:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:,1])
    plt.plot(fpr, tpr, label=name)


# 6. Plotting

plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()
