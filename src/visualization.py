import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_histograms(df, output_path="output/feature_histograms.png"):
    df.hist(bins=20, figsize=(12, 10))
    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def plot_correlation_matrix(df, output_path="output/feature_correlation.png"):
    corr = df.select_dtypes(include=["float64", "int64"]).corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm")
    plt.title("Feature correlation matrix")
    os.makedirs("output", exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def plot_confusion_matrix(cm, model_name, cmap="Blues"):
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap)
    plt.title(f"{model_name} - Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    os.makedirs("output", exist_ok=True)
    plt.savefig(f"output/confusion_matrix_{model_name.lower()}.png")
    plt.close()
