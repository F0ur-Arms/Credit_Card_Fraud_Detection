import pickle
import numpy as np

with open("../models/fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

def predict(transaction_features):
    """s
    transaction_features: list of features in correct order
    returns fraud probability
    """
    X = np.array(transaction_features).reshape(1, -1)

    # Scale Amount and Time (last two columns)
    X[:, -2:] = scaler.transform(X[:, -2:])

    prob = model.predict_proba(X)[0][1]
    return prob


# Example usage
if __name__ == "__main__":
    dummy_transaction = [0.1] * 30
    print("Fraud probability:", predict(dummy_transaction))
