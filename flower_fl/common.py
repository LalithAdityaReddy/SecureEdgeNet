import numpy as np
from utils.preprocess import load_data, preprocess, split_data, balance_data
from models.model import train_model

def get_data():
    df = load_data("data/creditcard.csv")
    df = preprocess(df)
    X, y = split_data(df)
    X_bal, y_bal = balance_data(X, y)
    return X_bal.values, y_bal.values

def split_bank_data():
    X, y = get_data()

    # Different strengths
    icici = (X[:15000], y[:15000])        # weak
    idbi = (X[15000:75000], y[15000:75000])  # medium
    sbi = (X[75000:], y[75000:])          # strong

    return icici, idbi, sbi

def init_model(X, y):
    return train_model(X, y)