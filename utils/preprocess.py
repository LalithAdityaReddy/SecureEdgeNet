import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df = df.drop(['Time'], axis=1)
    return df

def split_data(df):
    X = df.drop('Class', axis=1)
    y = df['Class']
    return X, y

def balance_data(X, y):
    print("Before SMOTE:", sum(y == 1))
    
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    
    print("After SMOTE:", sum(y_res == 1))
    return X_res, y_res