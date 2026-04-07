from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, average_precision_score

def train_model(X, y):
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model

def evaluate(model, X, y, threshold=0.5):
    probs = model.predict_proba(X)[:, 1]

    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(y, preds)
    precision = precision_score(y, preds)
    recall = recall_score(y, preds)
    auprc = average_precision_score(y, probs)

    return acc, precision, recall, auprc