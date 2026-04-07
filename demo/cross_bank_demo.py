import numpy as np
from models.model import train_model
from federated.federated import federated_avg


# 🔥 Create heterogeneity (different bank data quality)
def distort_data(X, noise_level=0.3):
    noise = np.random.normal(0, noise_level, X.shape)
    return X + noise


def simulate_cross_bank(clients):
    print("\n--- Cross Bank Learning Demo (Robust + Realistic) ---")

    # 🏦 Banks
    X_icici, y_icici = clients[0]
    X_idbi, y_idbi = clients[1]
    X_sbi, y_sbi = clients[2]

    # 🔥 Simulate real-world differences
    # ICICI → weak (noisy data)
    X_icici_small = distort_data(X_icici[:15000], noise_level=0.5)
    y_icici_small = y_icici[:15000]

    # IDBI → medium
    X_idbi_mid = distort_data(X_idbi[:60000], noise_level=0.2)
    y_idbi_mid = y_idbi[:60000]

    # SBI → strong (clean data)
    X_sbi_clean = X_sbi
    y_sbi_clean = y_sbi

    # Train models
    icici_model = train_model(X_icici_small, y_icici_small)
    idbi_model = train_model(X_idbi_mid, y_idbi_mid)
    sbi_model = train_model(X_sbi_clean, y_sbi_clean)

    # Federated models
    global_2 = federated_avg([icici_model, idbi_model])
    global_3 = federated_avg([icici_model, idbi_model, sbi_model])

    # 🔥 Select HARD fraud cases
    fraud_indices = np.where(y_icici_small == 1)[0]

    selected_cases = []

    for idx in fraud_indices:
        sample = X_icici_small[idx]
        prob = icici_model.predict_proba([sample])[0][1]

        if prob < 0.6:  # weak confidence → useful case
            selected_cases.append(idx)

        if len(selected_cases) >= 8:
            break

    # fallback if not enough hard cases
    if len(selected_cases) < 5:
        print("⚠️ Not enough hard cases, using random samples")
        selected_cases = fraud_indices[:8]

    print("\nTesting Multiple Fraud Cases...\n")

    improvements = []

    for i, idx in enumerate(selected_cases):
        sample = X_icici_small[idx]

        prob_icici = icici_model.predict_proba([sample])[0][1]
        prob_2 = global_2.predict_proba([sample])[0][1]
        prob_3 = global_3.predict_proba([sample])[0][1]

        improvement = prob_3 - prob_icici
        improvements.append(improvement)

        print(f"Case {i+1}:")
        print(f"  ICICI  : {prob_icici:.4f}")
        print(f"  +IDBI  : {prob_2:.4f}")
        print(f"  +SBI   : {prob_3:.4f}")
        print(f"  Gain   : {improvement:.4f}")

        if prob_icici < 0.5 and prob_3 > 0.7:
            print("  → Significant learning improvement ✅🔥")
        elif prob_3 > prob_icici:
            print("  → Moderate improvement ✅")
        else:
            print("  → No improvement ⚠️")

        print()

    # 📊 Summary
    avg_gain = np.mean(improvements)

    print("---- Summary ----")
    print(f"Average Improvement: {avg_gain:.4f}")

    if avg_gain > 0.2:
        print("Overall: Strong federated learning benefit ✅🔥")
    elif avg_gain > 0:
        print("Overall: Moderate benefit ✅")
    else:
        print("Overall: Limited improvement ⚠️")