import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    EMBED_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    MODEL_PATH,
    VOCAB_PATH,
    DEVICE,
)

from utils.dataloader import get_loader
from models.caption_model import ImageCaptioningModel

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
# DataLoader
# ======================================================

train_loader = get_loader(
    transform=transform,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# ======================================================
# Model
# ======================================================

vocab_size = len(train_loader.dataset.vocab.stoi)

model = ImageCaptioningModel(
    embed_size=EMBED_SIZE,
    hidden_size=HIDDEN_SIZE,
    vocab_size=vocab_size,
    num_layers=NUM_LAYERS
).to(DEVICE)

# ======================================================
# Load Existing Model
# ======================================================

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print("✅ Previous model loaded. Resuming training...")
else:
    print("🆕 No previous model found. Starting from scratch...")

# ======================================================
# Loss Function
# ======================================================

criterion = nn.CrossEntropyLoss(
    ignore_index=train_loader.dataset.vocab.stoi["<PAD>"]
)

# ======================================================
# Optimizer
# ======================================================

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ======================================================
# Training Loop
# ======================================================

# Epoch 1 is already completed
for epoch in range(7, NUM_EPOCHS):

    model.train()

    print("\n" + "=" * 60)
    print(f"🚀 Epoch {epoch+1}/{NUM_EPOCHS} Started")
    print("=" * 60)

    running_loss = 0.0

    for batch_idx, (images, captions) in enumerate(train_loader):

        # Move to GPU/CPU
        images = images.to(DEVICE)
        captions = captions.to(DEVICE)

        # Forward Pass
        outputs = model(images, captions)

        # Loss
        loss = criterion(
            outputs.reshape(-1, vocab_size),
            captions.reshape(-1)
        )

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Print every 100 batches
        if (batch_idx + 1) % 100 == 0 or batch_idx == 0:

            avg_loss = running_loss / (batch_idx + 1)

            print(
                f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
                f"Batch [{batch_idx+1}/{len(train_loader)}] | "
                f"Current Loss: {loss.item():.4f} | "
                f"Average Loss: {avg_loss:.4f}"
            )

    # ==================================================
    # Save Model
    # ==================================================

    torch.save(model.state_dict(), MODEL_PATH)
    train_loader.dataset.vocab.save(VOCAB_PATH)

    print("\n✅ Epoch Completed Successfully!")
    print(f"📉 Final Average Loss: {running_loss / len(train_loader):.4f}")
    print("💾 Model Saved Successfully!")

print("\n" + "=" * 60)
print("🎉 TRAINING FINISHED SUCCESSFULLY!")
print("=" * 60)
print(f"📁 Model Saved At : {MODEL_PATH}")
print(f"📁 Vocabulary Saved At : {VOCAB_PATH}")