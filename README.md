# Iris Species Classifier — Streamlit app

A Streamlit interface based on the final Iris assignment notebook.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `.streamlit/config.toml` (the README is optional).
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file to `app.py`.
5. Deploy, then copy the public app URL into the notebook's deployment section.

The app trains its model at startup, so no separate `.joblib` file is required.

## Model details

- Inputs: sepal length, sepal width, petal length, petal width (cm).
- Engineered features: petal length / sepal length; petal length × petal width; petal width; petal width / sepal width.
- Classifier: Random Forest with the best parameters reported by GridSearchCV in the notebook.
- The deployment model is refitted on all 149 unique Iris observations.
- Displayed confidence is the Random Forest class probability (tree-vote proportion), not a calibrated probability.

## Flower photo credits

- Iris setosa: U.S. Fish and Wildlife Service, public domain — https://commons.wikimedia.org/wiki/File:Wild_iris_flower_iris_setosa.jpg
- Iris versicolor: Nichole Ouellette, CC BY-SA 4.0 — https://commons.wikimedia.org/wiki/File:Iris_versicolor.jpg
- Iris virginica: Frank Mayfield, CC BY-SA 2.0 — https://commons.wikimedia.org/wiki/File:Iris_virginica.jpg
