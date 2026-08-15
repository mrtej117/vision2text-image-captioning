import torch
from PIL import Image
from torchvision import transforms

from config import (
    IMAGE_SIZE,
    EMBED_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    MODEL_PATH,
    VOCAB_PATH,
    FREQUENCY_THRESHOLD,
    DEVICE,
)

from models.caption_model import ImageCaptioningModel
from utils.vocabulary import Vocabulary

# ======================================================
# Image Transformations
# ======================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================================================
# Load Vocabulary
# ======================================================

vocab = Vocabulary(FREQUENCY_THRESHOLD)
vocab.load(VOCAB_PATH)

vocab_size = len(vocab.stoi)

# ======================================================
# Create Model
# ======================================================

model = ImageCaptioningModel(
    embed_size=EMBED_SIZE,
    hidden_size=HIDDEN_SIZE,
    vocab_size=vocab_size,
    num_layers=NUM_LAYERS
).to(DEVICE)

# ======================================================
# Load Trained Weights
# ======================================================

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

# ======================================================
# Load Image
# ======================================================
image_path = "1.jpg"   # Change this to your image

image = Image.open(image_path).convert("RGB")

image = transform(image).unsqueeze(0).to(DEVICE)

# ======================================================
# Generate Caption
# ======================================================

with torch.no_grad():
    caption = model.caption_image(image, vocab)

# ======================================================
# Print Caption
# ======================================================

print("\nGenerated Caption:")
print(" ".join(caption))




