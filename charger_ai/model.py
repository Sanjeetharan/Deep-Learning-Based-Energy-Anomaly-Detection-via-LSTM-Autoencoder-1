import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        n_features,
        hidden_size=64,
        latent_size=32,
        num_layers=1
    ):
        super().__init__()

        self.n_features = n_features

        # -----------------
        # Encoder
        # -----------------
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.enc_fc = nn.Linear(hidden_size, latent_size)

        # -----------------
        # Decoder
        # -----------------
        self.dec_fc = nn.Linear(latent_size, hidden_size)

        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Output projection
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        _, (h_n, _) = self.encoder(x)

        # Last layer hidden state
        h_last = h_n[-1]                      # (batch, hidden_size)

        latent = self.enc_fc(h_last)          # (batch, latent_size)

        dec_input = self.dec_fc(latent)       # (batch, hidden_size)

        seq_len = x.size(1)
        dec_input_seq = dec_input.unsqueeze(1).repeat(1, seq_len, 1)

        dec_out, _ = self.decoder(dec_input_seq)

        # Project decoder output to feature space
        out = self.output_layer(dec_out)      # (batch, seq_len, n_features)

        return out
