import torch
import torch.nn as nn


class DecoderRNN(nn.Module):
    """
    LSTM Decoder for Image Captioning.
    """

    def __init__(
        self,
        embed_size,
        hidden_size,
        vocab_size,
        num_layers,
        dropout=0.5
    ):
        super().__init__()

        # Word embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embed_size
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Fully connected output layer
        self.linear = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(self, features, captions):
        """
        Forward pass.

        Args:
            features: Image features from the encoder
                      Shape -> (batch_size, embed_size)

            captions: Caption tensor
                      Shape -> (batch_size, seq_length)

        Returns:
            outputs: Predicted vocabulary scores
                     Shape -> (batch_size, seq_length, vocab_size)
        """

        # Convert word IDs into embedding vectors
        embeddings = self.embedding(captions)

        # Apply dropout
        embeddings = self.dropout(embeddings)

        # Add image feature as the first input token
        features = features.unsqueeze(1)

        inputs = torch.cat(
            (features, embeddings[:, :-1, :]),
            dim=1
        )

        # Pass through LSTM
        hiddens, _ = self.lstm(inputs)

        # Predict next word
        outputs = self.linear(hiddens)

        return outputs

    def generate_caption(
        self,
        features,
        vocab,
        max_length=20
    ):
        """
        Generate a caption during inference.
        """

        generated_caption = []

        hidden = None

        inputs = features.unsqueeze(1)

        for _ in range(max_length):

            hiddens, hidden = self.lstm(inputs, hidden)

            outputs = self.linear(hiddens.squeeze(1))

            predicted = outputs.argmax(1)

            word = vocab.itos[predicted.item()]

            generated_caption.append(word)

            if word == "<EOS>":
                break

            inputs = self.embedding(predicted)

            inputs = inputs.unsqueeze(1)

        return generated_caption