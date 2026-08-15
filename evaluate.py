import json
import os
import time

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from nltk.translate.bleu_score import (
    corpus_bleu,
    SmoothingFunction
)

from config import (
    IMAGE_SIZE,
    EMBED_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    MODEL_PATH,
    VOCAB_PATH,
    FREQUENCY_THRESHOLD,
    DEVICE,
    VAL_IMAGE_DIR,
    VAL_CAPTION_FILE,
)

from models.caption_model import ImageCaptioningModel
from utils.vocabulary import Vocabulary


# ======================================================
# SETTINGS
# ======================================================

# None = evaluate the complete COCO validation set
# Example: 100 = evaluate only 100 images
MAX_IMAGES = None

# Number of examples to save/display
NUM_EXAMPLES = 10

OUTPUT_DIR = "outputs"

RESULTS_PATH = os.path.join(
    OUTPUT_DIR,
    "evaluation_results.json"
)

CAPTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "generated_captions.json"
)


# ======================================================
# CREATE OUTPUT DIRECTORY
# ======================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ======================================================
# IMAGE TRANSFORMATIONS
# ======================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ======================================================
# START
# ======================================================

print("=" * 70)
print("IMAGE CAPTIONING MODEL EVALUATION")
print("=" * 70)

print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

print()


# ======================================================
# CHECK FILES
# ======================================================

required_files = {
    "Model": MODEL_PATH,
    "Vocabulary": VOCAB_PATH,
    "Validation captions": VAL_CAPTION_FILE,
    "Validation images": VAL_IMAGE_DIR,
}

for name, path in required_files.items():

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"{name} not found:\n{path}"
        )


print("All required files found.")
print()


# ======================================================
# LOAD VOCABULARY
# ======================================================

print("Loading vocabulary...")

vocab = Vocabulary(
    FREQUENCY_THRESHOLD
)

vocab.load(
    VOCAB_PATH
)

vocab_size = len(
    vocab.stoi
)

print(
    f"Vocabulary size: {vocab_size}"
)

print()


# ======================================================
# CREATE MODEL
# ======================================================

print("Creating model...")

model = ImageCaptioningModel(
    embed_size=EMBED_SIZE,
    hidden_size=HIDDEN_SIZE,
    vocab_size=vocab_size,
    num_layers=NUM_LAYERS
).to(DEVICE)


# ======================================================
# LOAD TRAINED WEIGHTS
# ======================================================

print("Loading trained model...")

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(
    state_dict
)

model.eval()

print(
    "Trained model loaded successfully."
)

print()


# ======================================================
# LOAD COCO VALIDATION JSON
# ======================================================

print(
    "Loading COCO validation annotations..."
)

with open(
    VAL_CAPTION_FILE,
    "r",
    encoding="utf-8"
) as file:

    coco = json.load(file)


# ======================================================
# IMAGE ID → FILENAME
# ======================================================

image_id_to_filename = {
    image["id"]: image["file_name"]
    for image in coco["images"]
}


# ======================================================
# BUILD REFERENCE CAPTIONS
# ======================================================

references = {}

for annotation in coco["annotations"]:

    image_id = annotation["image_id"]

    caption = vocab.tokenizer(
        annotation["caption"]
    )

    if image_id not in references:

        references[image_id] = []

    references[image_id].append(
        caption
    )


# ======================================================
# LIMIT NUMBER OF IMAGES IF REQUESTED
# ======================================================

image_items = list(
    image_id_to_filename.items()
)

if MAX_IMAGES is not None:

    image_items = image_items[
        :MAX_IMAGES
    ]


print(
    f"Images to evaluate: {len(image_items)}"
)

print()


# ======================================================
# STORAGE
# ======================================================

all_references = []
all_hypotheses = []

generated_results = []

example_results = []

missing_images = 0

start_time = time.time()


# ======================================================
# EVALUATION
# ======================================================

print("Starting evaluation...")
print("-" * 70)


with torch.inference_mode():

    for count, (image_id, filename) in enumerate(
        tqdm(
            image_items,
            desc="Evaluating",
            unit="image"
        ),
        start=1
    ):

        # ------------------------------------------------
        # IMAGE PATH
        # ------------------------------------------------

        image_path = os.path.join(
            VAL_IMAGE_DIR,
            filename
        )


        # ------------------------------------------------
        # CHECK IMAGE
        # ------------------------------------------------

        if not os.path.exists(
            image_path
        ):

            missing_images += 1

            continue


        # ------------------------------------------------
        # LOAD IMAGE
        # ------------------------------------------------

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

        except Exception as error:

            print(
                f"\nCould not open {image_path}"
            )

            print(
                f"Error: {error}"
            )

            continue


        # ------------------------------------------------
        # TRANSFORM
        # ------------------------------------------------

        image = transform(
            image
        )


        # ------------------------------------------------
        # ADD BATCH DIMENSION
        # ------------------------------------------------

        image = image.unsqueeze(
            0
        )


        # ------------------------------------------------
        # MOVE TO CPU/GPU
        # ------------------------------------------------

        image = image.to(
            DEVICE
        )


        # ------------------------------------------------
        # GENERATE CAPTION
        # ------------------------------------------------

        generated_caption = (
            model.caption_image(
                image,
                vocab
            )
        )


        # ------------------------------------------------
        # REMOVE SPECIAL TOKENS
        # ------------------------------------------------

        generated_caption = [

            word

            for word in generated_caption

            if word not in [
                "<SOS>",
                "<EOS>",
                "<PAD>"
            ]

        ]


        # ------------------------------------------------
        # GET REFERENCES
        # ------------------------------------------------

        if image_id not in references:

            continue

        reference_captions = (
            references[image_id]
        )


        # ------------------------------------------------
        # STORE FOR BLEU
        # ------------------------------------------------

        all_references.append(
            reference_captions
        )

        all_hypotheses.append(
            generated_caption
        )


        # ------------------------------------------------
        # SAVE GENERATED CAPTION
        # ------------------------------------------------

        generated_results.append({

            "image_id": image_id,

            "file_name": filename,

            "generated_caption":
                " ".join(
                    generated_caption
                ),

            "reference_captions": [
                " ".join(
                    reference
                )

                for reference
                in reference_captions
            ]

        })


        # ------------------------------------------------
        # SAVE FIRST EXAMPLES
        # ------------------------------------------------

        if len(example_results) < NUM_EXAMPLES:

            example_results.append({

                "image_id": image_id,

                "file_name": filename,

                "generated_caption":
                    " ".join(
                        generated_caption
                    ),

                "reference_captions": [
                    " ".join(
                        reference
                    )

                    for reference
                    in reference_captions
                ]

            })


# ======================================================
# CHECK RESULTS
# ======================================================

if len(all_hypotheses) == 0:

    raise RuntimeError(
        "No captions were generated. "
        "Check your COCO validation paths."
    )


# ======================================================
# CALCULATE BLEU
# ======================================================

print()
print("Calculating BLEU scores...")


smooth = (
    SmoothingFunction().method1
)


# ------------------------------------------------------
# BLEU-1
# ------------------------------------------------------

bleu1 = corpus_bleu(

    all_references,

    all_hypotheses,

    weights=(
        1.0,
        0,
        0,
        0
    ),

    smoothing_function=smooth
)


# ------------------------------------------------------
# BLEU-2
# ------------------------------------------------------

bleu2 = corpus_bleu(

    all_references,

    all_hypotheses,

    weights=(
        0.5,
        0.5,
        0,
        0
    ),

    smoothing_function=smooth
)


# ------------------------------------------------------
# BLEU-3
# ------------------------------------------------------

bleu3 = corpus_bleu(

    all_references,

    all_hypotheses,

    weights=(
        1 / 3,
        1 / 3,
        1 / 3,
        0
    ),

    smoothing_function=smooth
)


# ------------------------------------------------------
# BLEU-4
# ------------------------------------------------------

bleu4 = corpus_bleu(

    all_references,

    all_hypotheses,

    weights=(
        0.25,
        0.25,
        0.25,
        0.25
    ),

    smoothing_function=smooth
)


# ======================================================
# CONVERT TO PERCENTAGE
# ======================================================

bleu1_percent = bleu1 * 100
bleu2_percent = bleu2 * 100
bleu3_percent = bleu3 * 100
bleu4_percent = bleu4 * 100


# ======================================================
# TIME
# ======================================================

elapsed_time = (
    time.time() - start_time
)


minutes = elapsed_time / 60


# ======================================================
# SAVE GENERATED CAPTIONS
# ======================================================

with open(
    CAPTIONS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        generated_results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ======================================================
# SAVE EVALUATION RESULTS
# ======================================================

evaluation_results = {

    "device": str(DEVICE),

    "model_path": MODEL_PATH,

    "validation_image_directory":
        VAL_IMAGE_DIR,

    "validation_caption_file":
        VAL_CAPTION_FILE,

    "images_requested":
        len(image_items),

    "images_evaluated":
        len(all_hypotheses),

    "missing_images":
        missing_images,

    "bleu_1":
        round(bleu1_percent, 4),

    "bleu_2":
        round(bleu2_percent, 4),

    "bleu_3":
        round(bleu3_percent, 4),

    "bleu_4":
        round(bleu4_percent, 4),

    "evaluation_time_minutes":
        round(minutes, 2),

    "examples":
        example_results

}


with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluation_results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ======================================================
# FINAL RESULTS
# ======================================================

print()
print("=" * 70)
print("IMAGE CAPTIONING EVALUATION RESULTS")
print("=" * 70)

print(
    f"Images evaluated : "
    f"{len(all_hypotheses)}"
)

print(
    f"Missing images   : "
    f"{missing_images}"
)

print()

print(
    f"BLEU-1 = "
    f"{bleu1_percent:.2f}%"
)

print(
    f"BLEU-2 = "
    f"{bleu2_percent:.2f}%"
)

print(
    f"BLEU-3 = "
    f"{bleu3_percent:.2f}%"
)

print(
    f"BLEU-4 = "
    f"{bleu4_percent:.2f}%"
)

print()

print(
    f"Evaluation time: "
    f"{minutes:.2f} minutes"
)

print()

print(
    f"Generated captions saved to:"
)

print(
    CAPTIONS_PATH
)

print()

print(
    f"Evaluation results saved to:"
)

print(
    RESULTS_PATH
)

print("=" * 70)
print("Evaluation completed successfully!")
print("=" * 70)