"""PyTorch CNN-GRU model definition for 24-hour ahead PJME electricity load forecasting."""

from typing import Tuple
import torch
import torch.nn as nn


class CNNGRU(nn.Module):
    """Hybrid 1D-CNN and GRU neural network for multi-step hourly load forecasting.

    Expected input shape : (batch_size, 168, 1)
    Expected output shape: (batch_size, 24)
    """

    def __init__(
        self,
        input_features: int = 1,
        seq_length: int = 168,
        forecast_horizon: int = 24,
        conv_channels: Tuple[int, int] = (32, 64),
        gru_hidden_size: int = 64,
        gru_num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Initialize the CNN-GRU architecture with CPU-friendly layer dimensions."""
        super().__init__()

        self.input_features = input_features
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon

        c1, c2 = conv_channels

        # 1D convolutional layers extract local temporal patterns across adjacent hours.
        # padding=1 with kernel_size=3 preserves the 168-hour sequence length.
        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=input_features,
                out_channels=c1,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=c1,
                out_channels=c2,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )

        # GRU learns longer-range sequential dependencies across the 168 hourly steps.
        gru_dropout = dropout if gru_num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=c2,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        # Fully connected output layer maps the final GRU state to the next 24 hours.
        self.fc = nn.Linear(gru_hidden_size, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass on input tensor of shape (batch_size, 168, 1)."""
        if x.dim() != 3:
            raise ValueError(
                f"Expected a 3D input tensor (batch_size, seq_length, features), got shape {tuple(x.shape)}."
            )

        # Conv1d expects (batch_size, channels, seq_length)
        x = x.permute(0, 2, 1)
        x = self.conv_layers(x)

        # GRU with batch_first=True expects (batch_size, seq_length, features)
        x = x.permute(0, 2, 1)
        gru_out, _ = self.gru(x)

        # Use the last time step's hidden representation to forecast the next 24 hours
        last_step_features = gru_out[:, -1, :]
        predictions = self.fc(last_step_features)
        return predictions


def main() -> None:
    """Create the CNNGRU model, run a dummy forward pass, and print shapes and architecture."""
    # Set CPU device explicitly for clarity
    device = torch.device("cpu")

    # Initialize the CNN-GRU model with default PJME dimensions (168 -> 24)
    model = CNNGRU(
        input_features=1,
        seq_length=168,
        forecast_horizon=24,
    ).to(device)
    model.eval()

    # Create a dummy batch matching (batch_size, 168, 1)
    batch_size = 16
    dummy_input = torch.randn(batch_size, 168, 1, device=device)

    # Perform a dummy forward pass without training or gradient tracking
    with torch.no_grad():
        dummy_output = model(dummy_input)

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )

    print("CNN-GRU Model Architecture:")
    print(model)
    print(f"\nTotal parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Input tensor shape  : {tuple(dummy_input.shape)}")
    print(f"Output tensor shape : {tuple(dummy_output.shape)}")


if __name__ == "__main__":
    main()
