import numpy as np
from sklearn.utils import shuffle


# -------------------------------
# CLIENT SPLIT (BANK SIMULATION)
# -------------------------------
def split_clients_realistic(X, y, num_clients=3):
    """
    Simulate different banks
    """
    X, y = shuffle(X, y, random_state=42)

    size = len(X) // num_clients
    clients = []

    for i in range(num_clients):
        start = i * size
        end = (i + 1) * size

        X_c = X[start:end]
        y_c = y[start:end]

        print(f"Bank {i+1} fraud ratio: {sum(y_c)/len(y_c):.4f}")

        clients.append((X_c, y_c))

    return clients


# -------------------------------
# FEDERATED MODEL (ENSEMBLE)
# -------------------------------
class FederatedModel:
    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        # Collect predictions from all models
        probs = [model.predict_proba(X)[:, 1] for model in self.models]

        # Average predictions
        avg_probs = np.mean(probs, axis=0)

        return np.vstack([1 - avg_probs, avg_probs]).T


# -------------------------------
# FEDERATED AGGREGATION
# -------------------------------
def federated_avg(models):
    """
    Instead of averaging weights,
    we average predictions (robust approach)
    """
    return FederatedModel(models)