# Vision2Text — Image Captioning with ResNet-50 and LSTM

Vision2Text is an image captioning system that takes an image as input and generates a natural language description of what's in it. The model is built from scratch using PyTorch, following the encoder-decoder approach from the *Show and Tell* paper. It uses a pretrained ResNet-50 to understand images and an LSTM network to produce captions word by word.

I built this project to learn how computer vision and natural language processing can be combined into a single pipeline. The model was trained for 10 epochs on the MS COCO 2017 dataset and evaluated on the full validation set of 5,000 images using BLEU scores.

---

## Table of Contents

- [What Problem Does This Solve?](#what-problem-does-this-solve)
- [How the Model Works](#how-the-model-works)
- [Architecture Overview](#architecture-overview)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Vocabulary](#vocabulary)
- [Encoder — ResNet-50](#encoder--resnet-50)
- [Decoder — LSTM](#decoder--lstm)
- [Training Process](#training-process)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Download the COCO Dataset](#download-the-coco-dataset)
  - [Train the Model](#train-the-model)
  - [Run Inference on Your Own Image](#run-inference-on-your-own-image)
  - [Evaluate the Model](#evaluate-the-model)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## What Problem Does This Solve?

Automatically describing the content of an image in natural language is a challenging task that sits at the intersection of computer vision and NLP. A model needs to not only recognize objects, scenes, and actions in an image but also express that understanding as a coherent English sentence.

Vision2Text addresses this by combining a CNN for visual understanding with an RNN for language generation. Given any image, it produces a descriptive caption like *"a man riding a skateboard down a sidewalk"* or *"a kitchen with a stove and a refrigerator"*.

---

## How the Model Works

The model follows the **encoder-decoder** framework:

1. An input image is resized and normalized, then passed through a **CNN encoder** (ResNet-50) to extract a compact feature vector that represents the visual content.
2. This feature vector is fed into an **LSTM decoder** as the first input token. The decoder then generates a caption one word at a time, where each predicted word is fed back as input for the next time step.
3. Generation stops when the model outputs an `<EOS>` (end-of-sequence) token or reaches a maximum length of 20 words.

---

## Architecture Overview

```
         Input Image
              │
              ▼
   ┌─────────────────────┐
   │  Resize to 224×224   │
   │  Normalize (ImageNet)│
   └─────────────────────┘
              │
              ▼
   ┌─────────────────────┐
   │   ResNet-50 Encoder  │
   │   (pretrained, frozen)│
   │   ─────────────────  │
   │   Linear: 2048 → 256 │
   │   BatchNorm1d(256)   │
   └─────────────────────┘
              │
              ▼
      256-D Image Features
              │
              ▼
   ┌─────────────────────┐
   │    LSTM Decoder      │
   │   ─────────────────  │
   │   Embedding(256)     │
   │   Dropout(0.5)       │
   │   LSTM(256, 512)     │
   │   Linear → vocab     │
   └─────────────────────┘
              │
              ▼
      Generated Caption
```

---

## Dataset

This project uses the **MS COCO (Common Objects in Context) 2017** dataset, which is one of the most widely used benchmarks for image captioning.

- **Training set:** ~118,000 images, each paired with 5 human-written captions
- **Validation set:** 5,000 images, each with 5 reference captions
- **Annotation format:** JSON (COCO captions format)

The training and validation sets are completely separate — the model never sees validation images during training. All evaluation is done on the held-out validation set.

> **Note:** The COCO dataset is not included in this repository because of its size (~19 GB for training images alone). See [Download the COCO Dataset](#download-the-coco-dataset) for instructions on how to get it.

---

## Preprocessing

Before being fed to the model, each image goes through these transformations:

1. **Resize** to 224×224 pixels (the input size expected by ResNet-50)
2. **Convert to tensor** (pixel values scaled to [0, 1])
3. **Normalize** using ImageNet statistics:
   - Mean: `[0.485, 0.456, 0.406]`
   - Std: `[0.229, 0.224, 0.225]`

These are standard preprocessing steps for any model that uses a pretrained ImageNet backbone.

---

## Vocabulary

The vocabulary is built from the training captions using a custom `Vocabulary` class (`utils/vocabulary.py`):

1. All captions are **lowercased** and **punctuation is removed**.
2. Captions are split into individual words (whitespace tokenization).
3. Word frequencies are counted across all training captions.
4. Only words that appear **5 or more times** are added to the vocabulary (controlled by `FREQUENCY_THRESHOLD = 5` in `config.py`). Rare words are mapped to `<UNK>`.

Four special tokens are used:

| Token   | Index | Purpose                              |
|---------|-------|--------------------------------------|
| `<PAD>` | 0     | Padding for batching variable-length captions |
| `<SOS>` | 1     | Start-of-sequence marker             |
| `<EOS>` | 2     | End-of-sequence marker               |
| `<UNK>` | 3     | Unknown / out-of-vocabulary words    |

The vocabulary is saved to `checkpoints/vocab.json` after training so it can be loaded during inference and evaluation without rebuilding it from the dataset.

---

## Encoder — ResNet-50

The encoder (`models/encoder.py`) uses a **pretrained ResNet-50** from torchvision as a fixed feature extractor:

- The final fully connected classification layer of ResNet-50 is **removed**. This leaves us with a 2048-dimensional feature vector for each image.
- All ResNet parameters are **frozen** — their weights are not updated during training. This saves memory and training time, and the pretrained ImageNet features are already highly expressive.
- A **linear layer** projects the 2048-D features down to the embedding size (256-D).
- **Batch normalization** is applied to the projected features for stable training.

So the encoder takes a 224×224 image and outputs a single 256-dimensional vector that summarizes the visual content.

---

## Decoder — LSTM

The decoder (`models/decoder.py`) generates captions using an **LSTM** (Long Short-Term Memory) network:

- An **embedding layer** converts each word index into a 256-dimensional dense vector.
- **Dropout (0.5)** is applied after the embedding layer to reduce overfitting.
- A **single-layer LSTM** with a hidden size of 512 processes the sequence. At each time step, it takes the current word embedding (or the image feature at the first step) and outputs a hidden state.
- A **fully connected layer** maps the LSTM output to vocabulary-sized logits. The word with the highest score is selected as the prediction.

During training, the decoder receives the ground-truth caption (teacher forcing). During inference, it uses **greedy decoding** — each predicted word is fed back as input for the next step until `<EOS>` is generated or the maximum length (20 words) is reached.

---

## Training Process

Training is handled by `train.py`. Here are the key details:

| Parameter       | Value                |
|-----------------|----------------------|
| Epochs          | 10                   |
| Batch Size      | 32                   |
| Optimizer       | Adam                 |
| Learning Rate   | 1×10⁻⁴              |
| Loss Function   | CrossEntropyLoss (ignoring `<PAD>` tokens) |
| Image Size      | 224 × 224            |
| Embed Size      | 256                  |
| Hidden Size     | 512                  |
| LSTM Layers     | 1                    |
| Dropout         | 0.5                  |
| Seed            | 42                   |

The training loop:
1. Loads images and their captions in batches of 32.
2. Passes images through the encoder to get feature vectors.
3. Passes features and ground-truth captions through the decoder (teacher forcing).
4. Computes cross-entropy loss between predicted and actual next words.
5. Backpropagates and updates the model weights using Adam.
6. Saves the model checkpoint (`checkpoints/image_caption_model.pth`) and vocabulary (`checkpoints/vocab.json`) after every epoch.

Training supports **resuming from a checkpoint** — if a saved model exists, it's loaded automatically before training continues.

---

## Inference

Inference is handled by `inference.py`. To caption a new image:

1. The image is loaded, resized to 224×224, and normalized.
2. The encoder extracts a 256-D feature vector.
3. The decoder generates words one at a time using greedy decoding.
4. The predicted caption is printed to the console.

You just need to set the `image_path` variable in `inference.py` to point to your image.

---

## Evaluation

The evaluation script (`evaluate.py`) runs the model on the entire COCO 2017 validation set and computes **BLEU scores** (Bilingual Evaluation Understudy), which measure how closely the generated captions match the human-written reference captions.

- **BLEU-1** measures unigram (single word) precision
- **BLEU-2** measures bigram precision
- **BLEU-3** measures trigram precision
- **BLEU-4** measures 4-gram precision

Higher BLEU scores mean the generated captions share more n-grams with the reference captions. BLEU-4 is the most commonly reported metric for image captioning.

Smoothing (method1 from NLTK) is applied to handle cases where shorter captions might have zero n-gram overlap at higher orders.

Results are saved to:
- `outputs/evaluation_results.json` — BLEU scores and sample predictions
- `outputs/generated_captions.json` — all generated captions for every validation image

---

## Results

The model was trained for 10 epochs and evaluated on the **full COCO 2017 validation set** (5,000 images, 0 missing). The validation set was kept completely separate from training and was used only for evaluation.

### Here is an example caption generated by this model:

<p align="center">
  <img src="examples/car.jpg" alt="Example: a car is parked on the side of the street" width="400">
</p>

| Metric   | Score    |
|----------|----------|
| BLEU-1   | 69.85%   |
| BLEU-2   | 52.28%   |
| BLEU-3   | 37.87%   |
| BLEU-4   | 27.40%   |

Evaluation was performed on GPU (CUDA) and took approximately 3.83 minutes.

### Sample Predictions

Here are some examples from the evaluation. Each image has 5 human-written reference captions; one representative reference is shown.

| Image File | Generated Caption | One of the Reference Captions |
|---|---|---|
| `000000397133.jpg` | a group of people standing around a kitchen | a person standing by a stove in a kitchen |
| `000000037777.jpg` | a kitchen with a stove and a refrigerator | a small kitchen has various appliances and a table |
| `000000087038.jpg` | a man riding a skateboard down a sidewalk | a man on a skateboard performs a trick at the skate park |
| `000000174482.jpg` | a bicycle is parked on the sidewalk by a bicycle | a bike sits parked next to a street |
| `000000403385.jpg` | a bathroom with a toilet and a sink | a shower toilet and sink in a basement bathroom |
| `000000480985.jpg` | a motorcycle parked in a garage next to a building | a motorcycle is parked inside of a building |
| `000000458054.jpg` | a row of white toilets sitting in a row | a row of white toilets sitting on top of a dirt ground |
| `000000331352.jpg` | a toilet with a sink and a toilet paper dispenser | a tan toilet and sink combination in a small room |

The model does a reasonable job of identifying objects and scenes, though it sometimes gets specific actions or details wrong (which is expected for a basic Show and Tell implementation).

---

## Project Structure

```
vision2text-image-captioning/
│
├── config.py                   # All hyperparameters, file paths, and settings
├── dataset.py                  # Custom PyTorch Dataset for COCO captions
├── train.py                    # Training script with checkpoint saving/resuming
├── inference.py                # Generate a caption for a single image
├── evaluate.py                 # Full evaluation on COCO val set with BLEU scores
├── requirements.txt            # Python dependencies
├── README.md
├── LICENSE
├── .gitignore
│
├── examples/
│   └── car.jpg                 # Example captioning result
│
├── models/
│   ├── encoder.py              # ResNet-50 CNN encoder (frozen, with projection)
│   ├── decoder.py              # LSTM decoder with greedy caption generation
│   └── caption_model.py        # Combined encoder-decoder model
│
├── utils/
│   ├── __init__.py
│   ├── vocabulary.py           # Vocabulary class — build, save, load, numericalize
│   └── dataloader.py           # DataLoader with padding collate function
│
├── checkpoints/                # [excluded from repo]
│   ├── image_caption_model.pth #   Trained model weights
│   └── vocab.json              #   Saved vocabulary
│
├── data/                       # [excluded from repo]
│   ├── train2017/              #   COCO training images (~118K)
│   ├── val2017/val2017/        #   COCO validation images (5K)
│   └── annotations/           #   COCO caption annotation JSONs
│
└── outputs/                    # [excluded from repo]
    ├── evaluation_results.json #   BLEU scores and examples
    └── generated_captions.json #   Generated captions for all val images
```

> Directories marked `[excluded from repo]` are generated locally during training/evaluation and are not included in the repository.

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- A CUDA-capable GPU is strongly recommended (training on CPU will be very slow)
- ~20 GB of disk space for the COCO dataset

### Installation

1. Clone this repository:

```bash
git clone https://github.com/mrtej117/vision2text-image-captioning.git
cd vision2text-image-captioning
```

2. Create a virtual environment (optional but recommended):

```bash
python -m venv .venv
```

Activate it:
- **Windows:** `.venv\Scripts\activate`
- **Linux/Mac:** `source .venv/bin/activate`

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Download the NLTK tokenizer data (needed for BLEU evaluation):

```python
import nltk
nltk.download('punkt')
```

### Download the COCO Dataset

The COCO 2017 dataset is not included in this repo. You need to download it from the official source and place the files in the `data/` directory.

**Download links (from [cocodataset.org](https://cocodataset.org/#download)):**

| File | Link | Size |
|------|------|------|
| Training images | [train2017.zip](http://images.cocodataset.org/zips/train2017.zip) | ~18 GB |
| Validation images | [val2017.zip](http://images.cocodataset.org/zips/val2017.zip) | ~1 GB |
| Annotations | [annotations_trainval2017.zip](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) | ~241 MB |

After downloading, extract them so the directory structure looks like this:

```
data/
├── train2017/                  # Extract train2017.zip here
│   ├── 000000000009.jpg
│   ├── 000000000025.jpg
│   └── ... (~118K images)
│
├── val2017/
│   └── val2017/                # Extract val2017.zip here
│       ├── 000000000139.jpg
│       ├── 000000000285.jpg
│       └── ... (5K images)
│
└── annotations/                # Extract annotations zip here
    ├── captions_train2017.json
    └── captions_val2017.json
```

> **Important:** The validation images should be inside `data/val2017/val2017/` (nested). This is how the default extraction creates the folder, and the project config expects this path.

### Train the Model

Once the dataset is in place, run:

```bash
python train.py
```

This will:
- Build the vocabulary from all training captions
- Train the model for the configured number of epochs (default: 10)
- Save the model checkpoint to `checkpoints/image_caption_model.pth`
- Save the vocabulary to `checkpoints/vocab.json`
- Print the training loss every 100 batches

If a checkpoint already exists, training will automatically resume from it.

### Run Inference on Your Own Image

1. Make sure you have a trained model saved at `checkpoints/image_caption_model.pth` and the vocabulary at `checkpoints/vocab.json`.

2. Open `inference.py` and change the `image_path` variable to point to your image:

```python
image_path = "your_image.jpg"   # Change this to your image
```

3. Run:

```bash
python inference.py
```

The generated caption will be printed in the terminal. For example:

```
Generated Caption:
a dog sitting on a bench in a park
```

### Evaluate the Model

To evaluate the trained model on the full COCO validation set:

```bash
python evaluate.py
```

This will:
- Load the trained model and vocabulary
- Generate captions for all 5,000 validation images
- Compute BLEU-1, BLEU-2, BLEU-3, and BLEU-4 scores
- Save detailed results to `outputs/evaluation_results.json`
- Save all generated captions to `outputs/generated_captions.json`

You can optionally limit the number of images by changing `MAX_IMAGES` in `evaluate.py` (set to `None` for the full validation set).

---

## Limitations

- **No attention mechanism.** The model compresses the entire image into a single 256-D vector, which means it can miss fine-grained details. Attention-based models can focus on different parts of the image while generating each word.
- **Greedy decoding.** The model always picks the single most likely word at each step. Beam search would explore multiple candidate sequences and usually produces better captions.
- **Repetition.** The model sometimes generates repetitive phrases (e.g., *"a bicycle is parked on the sidewalk by a bicycle"*), which is a common issue with basic LSTM decoders.
- **Generic captions.** The model tends to produce safe, generic descriptions rather than detailed or specific ones. It captures the general scene but often misses finer actions or attributes.
- **Frozen encoder.** The ResNet-50 encoder is completely frozen during training. Fine-tuning the later layers of ResNet might improve performance at the cost of longer training time.

---

## Future Improvements

- Add an **attention mechanism** (Bahdanau or Luong attention) so the decoder can focus on relevant image regions while generating each word.
- Implement **beam search** decoding instead of greedy decoding.
- **Fine-tune** the last few layers of ResNet-50 instead of keeping the entire encoder frozen.
- Try a stronger encoder backbone like **ResNet-101** or **EfficientNet**.
- Add **METEOR** and **CIDEr** evaluation metrics alongside BLEU.
- Build a simple **web interface** (Flask or Streamlit) for uploading images and viewing captions interactively.
- Experiment with **learning rate scheduling** and **gradient clipping** for more stable training.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

- [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555) — Vinyals et al., 2015
- [MS COCO Dataset](https://cocodataset.org/) — Lin et al., 2014
- [PyTorch](https://pytorch.org/) and [torchvision](https://pytorch.org/vision/)
- [NLTK](https://www.nltk.org/) for BLEU score computation
