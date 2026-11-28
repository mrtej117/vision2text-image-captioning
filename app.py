from html import escape
from pathlib import Path

import requests
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from config import (
    EMBED_SIZE,
    FREQUENCY_THRESHOLD,
    HIDDEN_SIZE,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_LAYERS,
    VOCAB_PATH,
)
from models.caption_model import ImageCaptioningModel
from utils.vocabulary import Vocabulary


st.set_page_config(
    page_title="Vision2Text – Image Caption Generator",
    page_icon="📷",
    layout="centered",
)

APP_DIR = Path(__file__).resolve().parent
CLOUD_MODEL_DIR = APP_DIR / ".vision2text_cache"
GITHUB_RELEASE_TAG = "vision2text-models-v1"
GITHUB_RELEASE_URL = (
    "https://github.com/mrtej117/vision2text-image-captioning/releases/download/"
    f"{GITHUB_RELEASE_TAG}"
)


def _download_release_asset(label, asset_name, destination):
    if destination.is_file() and destination.stat().st_size > 0:
        return destination

    CLOUD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".download")
    if temporary_path.exists():
        temporary_path.unlink()

    asset_url = f"{GITHUB_RELEASE_URL}/{asset_name}"
    try:
        with requests.get(asset_url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as downloaded_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        downloaded_file.write(chunk)
    except (OSError, requests.RequestException) as exc:
        if temporary_path.exists():
            temporary_path.unlink()
        raise RuntimeError(
            f"Could not download the {label} from the GitHub Release. "
            f"Confirm that release '{GITHUB_RELEASE_TAG}' is public and includes "
            f"the asset '{asset_name}'."
        ) from exc

    if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
        if temporary_path.exists():
            temporary_path.unlink()
        raise RuntimeError(
            f"The GitHub Release download for {label} was empty. "
            f"Check that '{asset_name}' is attached to release "
            f"'{GITHUB_RELEASE_TAG}'."
        )

    temporary_path.replace(destination)
    return destination


def _get_model_files():
    local_model_path = Path(MODEL_PATH)
    local_vocab_path = Path(VOCAB_PATH)
    if local_model_path.is_file() and local_vocab_path.is_file():
        return local_model_path, local_vocab_path

    model_path = _download_release_asset(
        "trained model",
        "image_caption_model.pth",
        CLOUD_MODEL_DIR / "image_caption_model.pth",
    )
    vocab_path = _download_release_asset(
        "vocabulary",
        "vocab.json",
        CLOUD_MODEL_DIR / "vocab.json",
    )
    return model_path, vocab_path


@st.cache_resource
def load_captioning_model():
    model_path, vocab_path = _get_model_files()
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")

    vocab = Vocabulary(FREQUENCY_THRESHOLD)
    vocab.load(str(vocab_path))
    vocab_size = len(vocab.stoi)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageCaptioningModel(
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        vocab_size=vocab_size,
        num_layers=NUM_LAYERS,
    ).to(device)

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Support older PyTorch versions that do not accept weights_only.
        checkpoint = torch.load(model_path, map_location=device)

    model.load_state_dict(checkpoint)
    model.eval()
    return model, vocab, device


image_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

st.markdown(
    """
    <style>
    .main .block-container { max-width: 820px; padding-top: 2rem; }
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: white;
        margin-bottom: 1.4rem;
    }
    .hero h1 { color: white; margin-bottom: 0.4rem; }
    .caption-card {
        padding: 1.1rem 1.3rem;
        border-left: 5px solid #176b87;
        border-radius: 8px;
        background: #f1f7fa;
        color: #102a43;
        font-size: 1.2rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Vision2Text – Image Caption Generator</h1>
      <p>Turn an image into a short, AI-generated description.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write(
    "This project uses a **ResNet-50 CNN encoder** to extract visual features "
    "and an **LSTM decoder** to generate a caption one word at a time."
)

uploaded_image = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, and PNG.",
)

if uploaded_image is not None:
    try:
        image = Image.open(uploaded_image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"That image could not be opened. Please choose another file. ({exc})")
    else:
        st.image(image, caption="Image preview", use_container_width=True)

        if st.button("Generate Caption", type="primary"):
            try:
                with st.spinner("Loading the model and generating a caption..."):
                    model, vocab, device = load_captioning_model()
                    image_tensor = image_transform(image).unsqueeze(0).to(device)
                    with torch.no_grad():
                        tokens = model.caption_image(image_tensor, vocab)
                    caption = " ".join(
                        token
                        for token in tokens
                        if token not in {"<SOS>", "<EOS>", "<PAD>"}
                    ).strip()
                if caption:
                    st.markdown("### Generated caption")
                    st.markdown(
                        f'<div class="caption-card">{escape(caption)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("The model did not generate a caption for this image.")
            except (
                FileNotFoundError,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
            ) as exc:
                st.error(f"Could not generate a caption: {exc}")

st.caption("Upload another image at any time to generate a new caption.")
