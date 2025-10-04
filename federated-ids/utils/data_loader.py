import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess(data_path, num_clients=5):
    df = pd.read_csv(data_path)

    # Encode labels (Normal = 0, Attack = 1)
    # The CSV header uses 'labels'
    df['labels'] = df['labels'].apply(lambda x: 0 if x == 'normal' else 1)

    # Drop categorical cols (simplification for now)
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("labels", axis=1).values
    y = df["labels"].values

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Convert to tensors
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_test = torch.tensor(X_train, dtype=torch.float32), torch.tensor(X_test, dtype=torch.float32)
    y_train, y_test = torch.tensor(y_train, dtype=torch.long), torch.tensor(y_test, dtype=torch.long)

    # Split into clients
    client_data = []
    split_size = len(X_train) // num_clients
    for i in range(num_clients):
        start, end = i*split_size, (i+1)*split_size
        client_data.append((X_train[start:end], y_train[start:end]))

    return client_data, (X_test, y_test), X_train.shape[1]
