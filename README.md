# SpamShield AI

An AI-powered email spam detection system built with Python, Machine Learning, and Streamlit.

## Features
- Email spam and legitimate email classification
- Bulk email classification using CSV uploads
- Interactive dashboard
- Model analytics and classification reports
- Prediction history

## Technologies
- Python
- Scikit-learn
- Pandas
- TF-IDF Vectorization
- Linear Support Vector Machine (SVM)
- Streamlit

## Project Structure
```text
AI-Spam-Email-Classifier/
├── app.py
├── train_model.py
├── train_email_models.py
├── prepare_email_data.py
├── download_email_data.py
├── check_email_data.py
├── dataset/
├── models/
├── reports/
├── screenshots/
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Download and prepare the datasets using the provided scripts.
4. Train the model using the training script.
5. Start the dashboard: `streamlit run app.py`

## Datasets
The project uses SMS Spam and Enron email datasets. Download or prepare the datasets locally before training. Dataset files are excluded from this repository.

## Model Evaluation
Evaluation metrics and model comparison reports are generated in the `reports/` directory after model training.

## Author
Polineni V. Sireesha
B.Tech – Computer Science and Engineering
QIS College of Engineering and Technology
