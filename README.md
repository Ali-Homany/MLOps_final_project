# Banking Intent Classifier (MLOps final project)

This project is a web app that classifies a customer's banking question into one of 77 intents ('card lost' or 'terminate account'... for example). Type a message, get the predicted intent and its confidence, plus the model version that produced it.

## Stack

| Area | Tool |
|---|---|
| Dataset | [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (77 intent classes) |
| Model | TF-IDF + Logistic Regression (scikit-learn) |
| App | FastAPI, Docker |
| Hosting | Render (HTTPS) |
| Data versioning | DVC with an AWS S3 remote |
| Experiments & registry | MLflow on DagsHub (the app serves the `champion` alias) |
| Automation | GitHub Actions (CI, staging, production deploy, continuous training) |
