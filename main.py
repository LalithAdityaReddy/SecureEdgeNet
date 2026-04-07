from utils.preprocess import load_data, preprocess, split_data, balance_data
from models.model import train_model, evaluate
from federated.federated import federated_avg, split_clients_realistic
from agentic.agent import decision

from models.nn_model import train_nn, predict_nn
from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
import numpy as np

from demo.cross_bank_demo import simulate_cross_bank

# 🔥 Database
from utils.database import init_db, insert_transaction, insert_prediction


def main():
    print("Loading data...")
    df = load_data("data/creditcard.csv")
    df = preprocess(df)

    # 🔥 Initialize DB
    init_db()

    X, y = split_data(df)

    print("\nApplying SMOTE...")
    X_bal, y_bal = balance_data(X, y)

    print("\nSplitting clients (Simulated Banks)...")
    clients = split_clients_realistic(X_bal.values, y_bal.values)

    models = []

    print("\nTraining local models (Logistic Regression)...")
    for i, (X_c, y_c) in enumerate(clients):
        print(f"\n🏦 Training Bank {i+1} Model...")
        print(f"Transactions: {len(y_c)}, Fraud cases: {sum(y_c)}")

        model = train_model(X_c, y_c)
        models.append(model)

    print("\nAggregating models (Federated Learning)...")
    global_model = federated_avg(models)

    print("\nEvaluating Global Model (Logistic Regression)...")
    acc, precision, recall, auprc = evaluate(global_model, X, y, threshold=0.9)

    print(f"\n--- Logistic Regression Results ---")
    print(f"Accuracy : {acc}")
    print(f"Precision: {precision}")
    print(f"Recall   : {recall}")
    print(f"AUPRC    : {auprc}")

    # 📊 Precision-Recall Curve
    print("\nGenerating Precision-Recall Curve...")
    probs = global_model.predict_proba(X)[:, 1]

    precision_vals, recall_vals, _ = precision_recall_curve(y, probs)

    plt.figure()
    plt.plot(recall_vals, precision_vals)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Fraud Detection)")
    plt.grid()

    plt.savefig("pr_curve.png")
    plt.show()

    # 🤖 Neural Network (comparison)
    print("\nTraining Neural Network (for comparison)...")
    nn_model = train_nn(X_bal.values, y_bal.values)

    probs_nn = predict_nn(nn_model, X.values)
    probs_nn = np.clip(probs_nn, 1e-6, 1 - 1e-6)

    auprc_nn = average_precision_score(y, probs_nn)

    print(f"\n--- Neural Network Results ---")
    print(f"AUPRC: {auprc_nn}")

    # 🤖 Agentic AI Decision
    print("\nTesting Agentic AI Decision...")
    prob = global_model.predict_proba([X.iloc[0]])[0][1]
    action = decision(prob)

    print(f"Fraud Probability: {prob}")
    print(f"Decision: {action}")

    # 🔥 Save to Database
    amount = float(X.iloc[0]["Amount"]) if "Amount" in X.columns else 0
    insert_transaction("ICICI", amount, 0)
    insert_prediction("ICICI", float(prob), action)

    print("\nSaved transaction & prediction to database.db ✅")

    # 🔥 Cross-bank demo
    simulate_cross_bank(clients)


if __name__ == "__main__":
    main()