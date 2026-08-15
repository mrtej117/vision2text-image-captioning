import os
import json

from PIL import Image   #It is a library used to open, edit, and save images in Python.

import torch
from torch.utils.data import Dataset    #Every custom PyTorch dataset inherits from this.

from config import TRAIN_IMAGE_DIR, TRAIN_CAPTION_FILE
from utils.vocabulary import Vocabulary
class COCODataset(Dataset):
    """
    Custom PyTorch Dataset for the COCO Image Captioning dataset.
    """

    def __init__(self, image_dir, caption_file, transform=None):

        self.image_dir = image_dir
        self.caption_file = caption_file
        self.transform = transform

        # Load COCO captions JSON
        with open(self.caption_file, "r") as file:
            self.coco = json.load(file)

        # Store annotations
        self.annotations = self.coco["annotations"]

        # Build image ID -> filename mapping
        self.image_id_to_filename = {
            image["id"]: image["file_name"]
            for image in self.coco["images"]
        }

        # Create vocabulary
        self.vocab = Vocabulary(5)

        captions = [
            annotation["caption"]
            for annotation in self.annotations
        ]

        self.vocab.build_vocabulary(captions)


    def __len__(self):
        """
        Returns the total number of caption annotations.
        """
        return len(self.annotations)






    def __getitem__(self, index):
        """
        Returns one image and its corresponding caption.
        """

        # Get one annotation
        annotation = self.annotations[index]

        # Extract image ID and caption
        image_id = annotation["image_id"]
        caption = annotation["caption"]

        # Get image filename
        image_filename = self.image_id_to_filename[image_id]

        # Build full image path
        image_path = os.path.join(self.image_dir, image_filename)

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Convert caption to token IDs
        caption = self.vocab.numericalize(caption)

        # Add <SOS> and <EOS>
        caption = (
            [self.vocab.stoi["<SOS>"]]
            + caption
            + [self.vocab.stoi["<EOS>"]]
        )

        caption = torch.tensor(caption)

        return image, caption   