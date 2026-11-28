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
SAMPLE_EXAMPLES = (
    {
        "key": "surfer",
        "title": "Surfer",
        "image": APP_DIR / "assets" / "sample_images" / "surfer.jpg",
        "caption": "A surfer rides a surfboard on a wave.",
        "credit": "Jeremy Bishop / Unsplash, CC0",
        "source": "https://commons.wikimedia.org/wiki/File:Surfer_under_a_wave_(Unsplash).jpg",
        "details": "An original photo shared under CC0, showing a surfer riding inside an ocean wave.",
    },
    {
        "key": "black-dog",
        "title": "Dog in the snow",
        "image": APP_DIR / "assets" / "sample_images" / "black_dog_snow.jpg",
        "caption": "A black dog plays in the snow.",
        "credit": "smerikal / Flickr, CC BY-SA 2.0 (cropped)",
        "source": "https://www.flickr.com/photos/smerikal/8427292166/",
        "details": "A black dog runs through snow. The sample is cropped from the COCO image to fit the card.",
    },
    {
        "key": "soccer-goalkeeper",
        "title": "Soccer goalkeeper",
        "image": APP_DIR / "assets" / "sample_images" / "soccer_goalkeeper.jpg",
        "caption": "A soccer player plays soccer.",
        "credit": "PattayaPatrol / Wikimedia Commons, CC BY-SA 4.0 (cropped)",
        "source": "https://commons.wikimedia.org/wiki/File:DFC_5336_A_tense_moment_as_a_striker_fires_a_shot_on_goal_while_the_goalkeeper_dives_to_make_the_save_during_a_nighttime_amateur_soccer_match.jpg",
        "details": "A goalkeeper dives toward the ball during a soccer match. The image is cropped to fit the card.",
    },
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


def _toggle_sample_details(state_key):
    st.session_state[state_key] = not st.session_state.get(state_key, False)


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


def _render_sample_examples():
    st.markdown(
        """
        <div class="hero">
          <h1>Sample Examples</h1>
          <p>Explore a few examples of image captioning before uploading your own image.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(3, gap="medium")
    for column, example in zip(columns, SAMPLE_EXAMPLES):
        with column:
            with st.container(border=True):
                if example["image"].is_file():
                    st.image(str(example["image"]), use_container_width=True)
                else:
                    st.error(f"Sample image is missing: {example['image'].name}")

                st.markdown(f"#### {example['title']}")
                st.markdown(f"**Caption:** {example['caption']}")

                details_key = f"show_details_{example['key']}"
                is_expanded = st.session_state.get(details_key, False)
                st.button(
                    "Hide Details" if is_expanded else "Show Details",
                    key=f"toggle_{details_key}",
                    type="primary",
                    use_container_width=True,
                    on_click=_toggle_sample_details,
                    args=(details_key,),
                )

                if is_expanded:
                    st.write(example["details"])
                    st.caption(example["credit"])
                    st.markdown(f"[Image source and license]({example['source']})")


st.markdown(
    """
    <style>
    .main .block-container { max-width: 1100px; padding-top: 2rem; }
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
    .prediction-card {
        margin: 0.6rem 0;
        padding: 1rem 1.2rem;
        border: 1px solid #d5e1e8;
        border-radius: 10px;
        background: #f7fafc;
        color: #102a43;
        font-size: 1.05rem;
    }
    .prediction-card-best {
        border: 2px solid #176b87;
        background: #e8f4f8;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background-color: #16803c;
        border-color: #16803c;
        color: #ffffff;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background-color: #11632e;
        border-color: #11632e;
        color: #ffffff;
    }
    @media (max-width: 760px) {
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: 0.75rem;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            flex: 1 1 100%;
            width: 100%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

selected_page = st.sidebar.radio(
    "Navigation",
    ("Image Caption Generator", "Sample Examples"),
)

if selected_page == "Sample Examples":
    _render_sample_examples()
else:
    st.markdown(
        """
        <div class="hero">
          <h1>Vision2Text – Image Caption Generator</h1>
          <p>Turn an image into five AI-generated descriptions.</p>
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
            st.error(
                f"That image could not be opened. Please choose another file. ({exc})"
            )
        else:
            st.image(image, caption="Image preview", use_container_width=True)

            if st.button("Generate Caption", type="primary"):
                try:
                    with st.spinner("Loading the model and generating captions..."):
                        model, vocab, device = load_captioning_model()
                        image_tensor = image_transform(image).unsqueeze(0).to(device)
                        captions = model.generate_captions(
                            image_tensor,
                            vocab,
                            num_captions=5,
                            beam_width=5,
                        )

                    if captions:
                        st.markdown("### 5 AI-Generated Captions")
                        if len(captions) < 5:
                            st.caption(
                                f"The model produced {len(captions)} unique caption(s)."
                            )
                        for index, caption in enumerate(captions):
                            card_class = (
                                "prediction-card prediction-card-best"
                                if index == 0
                                else "prediction-card"
                            )
                            label = (
                                f"Prediction {index + 1} · Best score"
                                if index == 0
                                else f"Prediction {index + 1}"
                            )
                            st.markdown(
                                f'<div class="{card_class}"><strong>{label}</strong>'
                                f'<p>{escape(caption)}</p></div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.warning("The model could not generate a caption for this image.")
                except (
                    FileNotFoundError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                ) as exc:
                    st.error(f"Could not generate captions: {exc}")

    st.caption("Upload another image at any time to generate new captions.")
