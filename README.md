# JobCheck - Fake Job Detection System
JobCheck is a Machine Learning-powered web application designed to help job seekers identify potentially fraudulent job postings. By analyzing job descriptions, requirements, company profiles etc the system calculates the probability of a job being fake and visualizes the results.

## Features

* User Authentication: Secure Login and Registration system for users.
* Interactive Dashboard: A user-friendly form to input job details.
* Real-time Prediction: Instantly classifies a job as "Real" or "Fake" using a trained Machine Learning model.
* Probability Visualization: Generates a dynamic Pie Chart showing the confidence score of the prediction.
* Data-Driven: Built on a dataset of real and fraudulent job postings to ensure accuracy.

## Tech Stack

* Backend: Python, Flask (Web Framework)
* Machine Learning: Scikit-Learn (Random Forest), Joblib
* Data Processing: Pandas, NumPy
* Visualization: Matplotlib
* Frontend: HTML5, CSS3
* Database: SQLite

## Overall Project Structure

JobCheck/
│
├── job_postings.csv        
├── train_model.py          
├── app.py                 
├── requirements.txt       
├── README.md             
│
├── models/                 
│   └── fake_job_model.pkl  
│
└── templates/              
    ├── base.html          
    ├── login.html         
    ├── register.html      
    └── dashboard.html     

## Dataset Statistics

The model is trained on a dataset containing 2,545 job postings:
Real Jobs(0): 1,476 (58%)
Fake Jobs(1): 1,069 (42%)