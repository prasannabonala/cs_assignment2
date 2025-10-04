from models.client_model import ClientModel
from models.server_model import Server
from utils.data_loader import load_and_preprocess
import torch
from torch.utils.data import DataLoader, TensorDataset
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def train_local(model, data, epochs=3, lr=1e-3, batch_size=64, device="cpu"):
    model.train()
    X, y = data
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    model.to(device)
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()

    # Return the trained model weights
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def main():
    # Hyperparameters
    ROUNDS = 5
    LOCAL_EPOCHS = 2
    LR = 1e-3
    BATCH_SIZE = 128
    NUM_CLIENTS = 5

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Server options for improvements
    # Toggle these to compare Baseline (all False/0) vs Improved (enable_dp/enable_quantization)
    ENABLE_DP = os.environ.get("FL_ENABLE_DP", "0") == "1"
    DP_CLIP_NORM = float(os.environ.get("FL_DP_CLIP_NORM", "1.0"))
    DP_NOISE_STD = float(os.environ.get("FL_DP_NOISE_STD", "0.05"))  # example noise level

    ENABLE_QUANT = os.environ.get("FL_ENABLE_QUANT", "0") == "1"
    QUANT_BITS = int(os.environ.get("FL_QUANT_BITS", "8"))

    # Load data
    client_data, test_data, input_dim = load_and_preprocess(
        data_path="data/kdd_test.csv", num_clients=NUM_CLIENTS
    )

    # Initialize global model and server
    global_model = ClientModel(input_dim=input_dim)
    server = Server(
        global_model,
        enable_dp=ENABLE_DP,
        dp_clip_norm=DP_CLIP_NORM,
        dp_noise_std=DP_NOISE_STD,
        enable_quantization=ENABLE_QUANT,
        quant_bits=QUANT_BITS,
    )

    print("Server config:")
    print({
        "enable_dp": ENABLE_DP,
        "dp_clip_norm": DP_CLIP_NORM,
        "dp_noise_std": DP_NOISE_STD,
        "enable_quantization": ENABLE_QUANT,
        "quant_bits": QUANT_BITS,
    })

    # Training loop
    acc_history = []
    for r in range(ROUNDS):
        client_states = []
        for data in client_data:
            client_model = ClientModel(input_dim=input_dim)
            client_model.load_state_dict(server.global_model.state_dict())
            state = train_local(
                client_model,
                data,
                epochs=LOCAL_EPOCHS,
                lr=LR,
                batch_size=BATCH_SIZE,
                device=device,
            )
            client_states.append(state)

        # Aggregate at server
        server.aggregate(client_states)

        # Evaluate global model
        acc = server.evaluate(test_data)
        print(f"Round {r+1}, Test Accuracy: {acc:.4f}")
        acc_history.append(acc)

    # Create output directory
    os.makedirs("outputs", exist_ok=True)

    # Plot accuracy over rounds
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(acc_history) + 1), acc_history, marker='o')
    plt.title("Federated Learning Accuracy per Round")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/accuracy.png", dpi=150)
    plt.close()

    # Confusion matrix on test set
    server.global_model.eval()
    X_test, y_test = test_data
    with torch.no_grad():
        preds = torch.argmax(server.global_model(X_test), dim=1).cpu()
    y_true = y_test.cpu()
    cm = confusion_matrix(y_true.numpy(), preds.numpy(), labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["normal", "attack"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix (Test)")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
