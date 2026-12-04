# Iris Species Classifier

Run the streamlit app using the following commands:
## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Model details

- Inputs: sepal length, sepal width, petal length, petal width (cm).
- Engineered features: petal length / sepal length; petal length × petal width; petal width; petal width / sepal width.
- Classifier: Random Forest with the best parameters reported by GridSearchCV in the notebook.
- The deployment model is refitted on all 149 unique Iris observations.
