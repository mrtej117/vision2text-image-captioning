import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from dataset import COCODataset
from config import (
    TRAIN_IMAGE_DIR,
    TRAIN_CAPTION_FILE,
    BATCH_SIZE,
    NUM_WORKERS
)


class Collate:
    """
    Pads captions in a batch so they all have the same length.
    """

    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):

        images = []
        captions = []

        for image, caption in batch:
            images.append(image)
            captions.append(caption)

        # Stack images into a single tensor
        images = torch.stack(images)

        # Pad captions to the same length
        captions = pad_sequence(
            captions,
            batch_first=True,
            padding_value=self.pad_idx
        )

        return images, captions


def get_loader(
    image_dir=TRAIN_IMAGE_DIR,
    caption_file=TRAIN_CAPTION_FILE,
    transform=None,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    shuffle=True
):
    """
    Creates and returns a PyTorch DataLoader.
    """

    dataset = COCODataset(
        image_dir=image_dir,
        caption_file=caption_file,
        transform=transform
    )

    pad_idx = dataset.vocab.stoi["<PAD>"]

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=Collate(pad_idx)
    )

    return loader