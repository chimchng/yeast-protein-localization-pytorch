import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from ucimlrepo import fetch_ucirepo

from model import ProteinMLP

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_and_preprocess_data():
    yeast = fetch_ucirepo(id=110)
    X = yeast.data.features.values
    y = yeast.data.targets.values.ravel()

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    class_names = encoder.classes_

    # Stratified split before scaling to prevent data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_test, dtype=torch.long),
        class_names,
    )

def train_experiment(
    model: nn.Module,
    train_loader: DataLoader,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 120,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    class_weights: torch.Tensor = None,
):
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses = []
    val_losses = []

    for _ in range(epochs):
        model.train()
        batch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            batch_loss += loss.item() * batch_x.size(0)

        train_losses.append(batch_loss / len(train_loader.dataset))

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test)
            val_loss = criterion(val_logits, y_test).item()
            val_losses.append(val_loss)

    model.eval()
    with torch.no_grad():
        final_preds = torch.argmax(model(X_test), dim=1).numpy()

    y_true = y_test.numpy()
    acc = accuracy_score(y_true, final_preds)
    macro_f1 = f1_score(y_true, final_preds, average="macro")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "predictions": final_preds,
    }

def save_plots(results: dict, y_true: np.ndarray, class_names: np.ndarray, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(10, 5))
    for name, res in results.items():
        plt.plot(res["val_losses"], label=name, linewidth=2)
    plt.title("Validation Loss Comparison by Strategy")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "validation_loss_comparison.png"), dpi=300)
    plt.close()

    best_model_name = max(results, key=lambda k: results[k]["macro_f1"])
    best_preds = results[best_model_name]["predictions"]
    cm = confusion_matrix(y_true, best_preds)

    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - Best Model ({best_model_name})")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix_best_model.png"), dpi=300)
    plt.close()

def main():
    set_seed(42)
    X_train, X_test, y_train, y_test, class_names = load_and_preprocess_data()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

    weights_np = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train.numpy()), y=y_train.numpy()
    )
    class_weights = torch.tensor(weights_np, dtype=torch.float32)

    experiments = {
        "Baseline MLP": {"dropout": 0.0, "weight_decay": 0.0, "weights": None},
        "MLP + Dropout (0.3)": {"dropout": 0.3, "weight_decay": 0.0, "weights": None},
        "MLP + L2 (Weight Decay)": {"dropout": 0.0, "weight_decay": 1e-3, "weights": None},
        "MLP + Class Weights": {"dropout": 0.0, "weight_decay": 0.0, "weights": class_weights},
    }

    results = {}
    summary_rows = []

    for name, cfg in experiments.items():
        set_seed(42)
        model = ProteinMLP(
            input_dim=X_train.shape[1],
            hidden_dim=32,
            output_dim=len(class_names),
            dropout_rate=cfg["dropout"],
        )
        res = train_experiment(
            model=model,
            train_loader=train_loader,
            X_test=X_test,
            y_test=y_test,
            weight_decay=cfg["weight_decay"],
            class_weights=cfg["weights"],
        )
        results[name] = res
        summary_rows.append(
            {
                "Strategy": name,
                "Test Accuracy": f"{res['accuracy']*100:.2f}%",
                "Macro F1-Score": f"{res['macro_f1']:.4f}",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== Test Set Results Summary ===")
    print(summary_df.to_string(index=False))

    save_plots(results, y_test.numpy(), class_names)
    print("\nDiagnostic charts successfully saved to 'outputs/'.")

if __name__ == "__main__":
    main()
