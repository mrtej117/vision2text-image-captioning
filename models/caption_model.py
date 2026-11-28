import torch
import torch.nn as nn

from models.encoder import EncoderCNN
from models.decoder import DecoderRNN


class ImageCaptioningModel(nn.Module):
    """
    Complete Image Captioning Model
    (Encoder + Decoder)
    """

    def __init__(
        self,
        embed_size,
        hidden_size,
        vocab_size,
        num_layers
    ):
        super().__init__()

        # CNN Encoder
        self.encoder = EncoderCNN(embed_size)

        # RNN Decoder
        self.decoder = DecoderRNN(
            embed_size,
            hidden_size,
            vocab_size,
            num_layers
        )

    def forward(self, images, captions):
        """
        Forward pass through the complete model.
        """

        features = self.encoder(images)

        outputs = self.decoder(features, captions)

        return outputs

    def caption_image(
        self,
        image,
        vocab,
        max_length=20
    ):
        """
        Generate a caption for a single image.
        """

        features = self.encoder(image)

        caption = self.decoder.generate_caption(
            features,
            vocab,
            max_length
        )

        return caption

    @torch.no_grad()
    def generate_captions(
        self,
        image,
        vocab,
        num_captions=5,
        beam_width=5,
        max_length=20,
        diversity_penalty=0.8,
    ):
        """Generate multiple candidate captions for one image."""
        features = self.encoder(image)
        return self.decoder.generate_captions(
            features,
            vocab,
            num_captions=num_captions,
            beam_width=beam_width,
            max_length=max_length,
            diversity_penalty=diversity_penalty,
        )