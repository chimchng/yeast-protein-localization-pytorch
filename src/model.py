import torch.nn as nn

class ProteinMLP(nn.Module):
    """Perceptrón Multicapa (MLP) para clasificación de localización celular de proteínas."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 32, output_dim: int = 10, dropout_rate: float = 0.0):
        super().__init__()
        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        ]
        if dropout_rate > 0.0:
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
