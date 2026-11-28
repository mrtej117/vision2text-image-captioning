import os
from html import escape
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from streamlit.errors import StreamlitSecretNotFoundError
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

# Map these two Drive IDs to the correct files after checking them:
# 1pAcGmp8EsXUeXtssfquUarl5GuU7G_Gh
# 1BzFNzWvGyzT4mJDxq96A-314BdZcmBEd
MODEL_FILE_ID_SECRET = "MODEL_FILE_ID"
VOCAB_FILE_ID_SECRET = "VOCAB_FILE_ID"


def _secret(name, default=""):
    """Read an optional Streamlit secret, while allowing local runs without one."""
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


def _is_cloud_mode():
    return (
        os.environ.get("VISION2TEXT_CLOUD", "").lower() == "true"
        or str(_secret("VISION2TEXT_CLOUD", "false")).lower() == "true"
    )


def _get_model_files():
    local_model_path = Path(MODEL_PATH)
    local_vocab_path = Path(VOCAB_PATH)
    if local_model_path.is_file() and local_vocab_path.is_file():
        return local_model_path, local_vocab_path

    if not _is_cloud_mode():
        return local_model_path, local_vocab_path

    model_file_id = str(_secret(MODEL_FILE_ID_SECRET)).strip()
    vocab_file_id = str(_secret(VOCAB_FILE_ID_SECRET)).strip()
    if not model_file_id or not vocab_file_id:
        raise RuntimeError(
            "Cloud model files are not configured. In Streamlit Community "
            "Cloud, add VISION2TEXT_CLOUD = \"true\", MODEL_FILE_ID, and "
            "VOCAB_FILE_ID in the app's Secrets settings. Check which of "
            "your two Google Drive IDs belongs to each file before mapping them."
        )

    try:
        import gdown
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The gdown package is required to download model files in cloud mode."
        ) from exc

    CLOUD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    files = (
        ("trained model", model_file_id, CLOUD_MODEL_DIR / "image_caption_model.pth"),
        ("vocabulary", vocab_file_id, CLOUD_MODEL_DIR / "vocab.json"),
    )

    for label, file_id, destination in files:
        if destination.is_file() and destination.stat().st_size > 0:
            continue

        if destination.exists():
            destination.unlink()

        try:
            downloaded_path = gdown.download(
                id=file_id,
                output=str(destination),
                quiet=True,
            )
        except (
            OSError,
            gdown.DownloadError,
            requests.exceptions.RequestException,
        ) as exc:
            raise RuntimeError(
                f"Could not download the {label} from Google Drive. "
                "Check the Drive ID, sharing permissions, and cloud logs."
            ) from exc

        if not downloaded_path or not destination.is_file():
            raise RuntimeError(
                f"Google Drive did not provide the {label}. Check the Drive ID "
                "and make sure the file is shared with anyone who has the link."
            )
        if destination.stat().st_size == 0:
            destination.unlink()
            raise RuntimeError(
                f"The downloaded {label} is empty. Check the Google Drive file "
                "and try deploying again."
            )

    return files[0][2], files[1][2]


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
        font-size: 1.2rem;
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
