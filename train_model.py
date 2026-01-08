import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
# from sklearn.metrics import classification_report

def train():
    """
    Trains the model and returns the accuracy score.
    """
    # Ensure models directory exists
    if not os.path.exists('models'):
        os.makedirs('models')

    if not os.path.exists('job_postings.csv'):
        raise FileNotFoundError("job_postings.csv not found.")

    df = pd.read_csv('job_postings.csv')

    # fill NaNs
    df = df.fillna(' ')

    # Combine relevant text columns for the model
    df['text_features'] = df['title'] + " " + df['location'] + " " + \
                          df['company_profile'] + " " + df['requirements'] + " " + \
                          df['employment_type'] + " " + df['required_experience'] + " " + \
                          df['required_education'] + " " + df['industry'] + " " + \
                          df['salary_range']

    X = df['text_features']
    y = df['fraudulent']

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create a Pipeline
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    model_pipeline.fit(X_train, y_train)
    
    # Evaluate
    accuracy = model_pipeline.score(X_test, y_test)

    # Save the model
    joblib.dump(model_pipeline, 'models/fake_job_model.pkl')
    
    return accuracy

if __name__ == "__main__":
    print("Training model...")
    try:
        acc = train()
        print(f"Done! Accuracy: {acc}")
    except Exception as e:
        print(f"Error: {e}")