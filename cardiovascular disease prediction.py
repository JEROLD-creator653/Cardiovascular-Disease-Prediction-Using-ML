import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from termcolor import colored
import warnings
warnings.filterwarnings('ignore')

data = pd.read_csv('heart.csv')
X = data[['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']]
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")

def interpret_prediction(prediction, patient_data):
    result = "Coronary Artery Disease Detected" if prediction == 1 else "No Coronary Artery Disease Detected"
    color = 'red' if prediction == 1 else 'green'
    explanation = "Key factors: "
    if prediction == 1:
        factors = []
        if patient_data['cp'] >= 2: factors.append(f"high chest pain type ({patient_data['cp']})")
        if patient_data['oldpeak'] >= 2: factors.append(f"high ST depression ({patient_data['oldpeak']})")
        if patient_data['ca'] >= 2: factors.append(f"multiple major vessels affected ({patient_data['ca']})")
        if patient_data['thal'] == 3: factors.append(f"thalassemia defect ({patient_data['thal']})")
        explanation += ", ".join(factors) if factors else "elevated risk factors."
    else:
        if patient_data['cp'] == 1 or 0.5 <= patient_data['oldpeak'] < 2:
            color = 'yellow'
            explanation += "borderline risk factors (e.g., mild chest pain or moderate ST depression)."
        else:
            explanation += "low or normal risk factors (e.g., low chest pain, normal ST depression)."
    return colored(f"{result}\n  {explanation}", color)

new_patients_data = pd.read_csv('new_patients.csv')
new_patients_features = new_patients_data[['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']]
patient_predictions = model.predict(new_patients_features)
print("\nPredictions and Explanations for 5 New Patients:")
for i, (pred, patient) in enumerate(zip(patient_predictions, new_patients_data.to_dict('records'))):
    print(f"Patient {i+1}: {interpret_prediction(pred, patient)}")

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance.head())

plt.figure(figsize=(10, 6))
plt.bar(feature_importance['Feature'], feature_importance['Importance'], color='skyblue')
plt.title('Feature Importance for Heart Disease Prediction')
plt.xlabel('Features')
plt.ylabel('Importance')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()