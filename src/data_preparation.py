import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

def load_and_prepare_data(path="data/tumor_data.csv"):
    print("Loading data...")
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} records and {df.shape[1]} columns.")

    df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
    print(f"After dropping columns: {df.shape[1]} columns remaining.")

    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    print(f"Encoded 'diagnosis' column:\n{df['diagnosis'].value_counts()}")

    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]
    print(f"Features (X): {X.shape}, Labels (y): {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data has been standardized (mean ≈ 0, std ≈ 1).")


    print("\n Verification of standardization:")
    print(f"Train mean: {np.mean(X_train_scaled, axis=0)[:5]} ...")
    print(f"Train std:  {np.std(X_train_scaled, axis=0)[:5]} ...")
    print(f"Test mean:  {np.mean(X_test_scaled, axis=0)[:5]} ...")
    print(f"Test std:   {np.std(X_test_scaled, axis=0)[:5]} ...\n")


    os.makedirs("output", exist_ok=True)
    df.to_csv("output/cleaned_data.csv", index=False)
    print("Cleaned data saved to 'output/cleaned_data.csv'")

    pd.DataFrame(X_train_scaled).to_csv("output/X_train_scaled.csv", index=False)
    pd.DataFrame(X_test_scaled).to_csv("output/X_test_scaled.csv", index=False)
    y_train.to_csv("output/y_train.csv", index=False)
    y_test.to_csv("output/y_test.csv", index=False)

    np.save("output/X_train_scaled.npy", X_train_scaled)
    np.save("output/X_test_scaled.npy", X_test_scaled)
    np.save("output/y_train.npy", y_train.to_numpy())
    np.save("output/y_test.npy", y_test.to_numpy())

    print("Data saved as CSV and NPY files in the 'output/' folder.")

    return df, X_train_scaled, X_test_scaled, y_train, y_test, scaler
