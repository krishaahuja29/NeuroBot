import torch
import torch.nn as nn


class CNNTransformer(nn.Module):

    def __init__(
        self,
        num_classes=3,
        d_model=128,
        num_heads=8,
        num_layers=2
    ):
        super().__init__()

        # CNN Feature Extractor
        self.cnn = nn.Sequential(

            nn.Conv2d(
                1, 16,
                kernel_size=(3, 7),
                padding=(1, 3)
            ),

            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                16, 32,
                kernel_size=(3, 5),
                padding=(1, 2)
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=(3, 3),
                padding=(1, 1)
            ),

            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # Projection
        self.projection = nn.Linear(
            64 * 16,
            d_model
        )

        # Positional Embedding
        self.positional_embedding = nn.Parameter(
            torch.randn(1, 80, d_model)
        )

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Classifier
        self.classifier = nn.Sequential(

            nn.LayerNorm(d_model),

            nn.Linear(d_model, 64),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.cnn(x)

        x = x.permute(0, 3, 1, 2)

        x = x.reshape(
            x.size(0),
            x.size(1),
            -1
        )

        x = self.projection(x)

        x = x + self.positional_embedding

        x = self.transformer(x)

        x = x.mean(dim=1)

        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = CNNTransformer()

    x = torch.randn(32, 64, 320)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == (32, 3)

    print("Original CNNTransformer working successfully.")