import os
import re
from importlib.util import find_spec
from pathlib import Path


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

DEFAULT_DIFFUSION_MODEL = os.getenv("CROCHET_DIFFUSION_MODEL", "dg845/tiny-random-stable-diffusion")
DEFAULT_IMAGE_STEPS = int(os.getenv("CROCHET_IMAGE_STEPS", "12"))
DEFAULT_IMAGE_SIZE = int(os.getenv("CROCHET_IMAGE_SIZE", "256"))

_PIPELINE = None
_LAST_IMAGE_ERROR = ""


def slugify(value):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug or "crochet-image"


def diffusion_status():
    dependencies_available = diffusion_dependencies_available()

    return {
        "model": DEFAULT_DIFFUSION_MODEL,
        "ready": dependencies_available and _LAST_IMAGE_ERROR == "",
        "dependencies_available": dependencies_available,
        "last_error": _LAST_IMAGE_ERROR,
        "steps": DEFAULT_IMAGE_STEPS,
        "size": DEFAULT_IMAGE_SIZE,
    }


def diffusion_dependencies_available():
    return find_spec("diffusers") is not None and find_spec("PIL") is not None


def generate_crochet_image(prompt, title, output_dir):
    global _LAST_IMAGE_ERROR

    if not prompt.strip():
        return {"ok": False, "error": "No image prompt was provided."}

    try:
        pipe = load_pipeline()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        negative_prompt = (
            "blurry, low quality, distorted stitches, extra objects, hands, text, watermark, "
            "logo, messy background, deformed crochet"
        )

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=DEFAULT_IMAGE_STEPS,
            height=DEFAULT_IMAGE_SIZE,
            width=DEFAULT_IMAGE_SIZE,
        )

        image = result.images[0]
        filename = unique_filename(output_dir, title)
        image_path = output_dir / filename
        image.save(image_path)
        _LAST_IMAGE_ERROR = ""

        return {"ok": True, "filename": filename, "path": str(image_path)}
    except Exception as exc:
        _LAST_IMAGE_ERROR = str(exc)
        return {"ok": False, "error": friendly_error(exc)}


def load_pipeline():
    global _PIPELINE

    if _PIPELINE is not None:
        return _PIPELINE

    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Diffusion dependencies are not installed. Run: pip install diffusers accelerate Pillow"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        DEFAULT_DIFFUSION_MODEL,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    if device == "cuda":
        pipe = pipe.to(device)
    else:
        pipe = pipe.to(device)
        try:
            pipe.enable_attention_slicing()
        except AttributeError:
            pass

    safety_checker_disabled = os.getenv("CROCHET_DISABLE_SAFETY_CHECKER", "").lower() in {"1", "true", "yes"}
    if safety_checker_disabled:
        pipe.safety_checker = None

    _PIPELINE = pipe
    return _PIPELINE


def unique_filename(output_dir, title):
    base = slugify(title)
    candidate = f"{base}.png"
    counter = 2

    while (output_dir / candidate).exists():
        candidate = f"{base}-{counter}.png"
        counter += 1

    return candidate


def friendly_error(exc):
    message = str(exc)

    if "Diffusion dependencies are not installed" in message:
        return message

    if "Cannot load" in message or "not found" in message or "does not appear" in message:
        return (
            "The diffusion model is not available locally. Install/download a compatible model, "
            "or set CROCHET_DIFFUSION_MODEL to a local model path."
        )

    if "CUDA out of memory" in message:
        return "The GPU ran out of memory. Try a smaller CROCHET_IMAGE_SIZE or fewer CROCHET_IMAGE_STEPS."

    return message
