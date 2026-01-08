import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# 1. Load Data
print("Loading data...")
try:
    df = pd.read_csv('job_postings.csv')
except FileNotFoundError:
    print("Error: job_postings.csv not found.")
    exit()

df = df.fillna(' ')
df['text_features'] = df['title'] + " " + df['location'] + " " + \
                      df['company_profile'] + " " + df['requirements'] + " " + \
                      df['employment_type'] + " " + df['required_experience'] + " " + \
                      df['required_education'] + " " + df['industry'] + " " + \
                      df['salary_range']

X = df['text_features']
y = df['fraudulent']

# 2. Split Data (Must use same seed as training to be fair)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Load Model
print("Loading model...")
try:
    model = joblib.load('models/fake_job_model.pkl')
except:
    print("Model not found. Please run train_model.py first.")
    exit()

# 4. Predict
print("Testing model...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1] # Probability estimates

# 5. Generate Visualizations

# A. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
print("Saved confusion_matrix.png")

# B. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')
print("Saved roc_curve.png")

# 6. Print Report
print("\n" + "="*30)
print("FINAL ACCURACY REPORT")
print("="*30)
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))