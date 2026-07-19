# Crochet AI

Crochet AI is a research prototype that generates flat crochet patterns from natural language prompts. It combines a growing handmade crochet dataset with Retrieval-Augmented Generation (RAG), relevance checking, and local open-source LLM generation.

The goal is simple: if the dataset has a useful crochet pattern, the app uses it as context. If the dataset does not have a close match, the app asks the AI model to break the requested object into flat crochet parts and generate a new pattern draft.

## Features

- Browse the crochet pattern dataset
- Search and retrieve similar patterns
- Generate AI-assisted crochet pattern drafts
- Save useful AI-generated drafts into the dataset
- Add new dataset patterns and upload images
- Store pattern data in JSON
- Serve crochet images from the local dataset
- Use FAISS + sentence embeddings for semantic retrieval
- Use Ollama / Llama 3.2 for local AI generation when available
- Generate crochet reference images with a diffusion model when configured
- Fall back safely when a model is unavailable

## Tech Stack

- Python
- Flask
- FAISS
- Sentence Transformers
- scikit-learn
- Ollama / Llama 3.2
- HTML, CSS, Jinja templates
- JSON dataset

## How It Works

1. The user enters a prompt, such as `flower coaster` or `bell`.
2. The app converts the prompt and dataset patterns into embeddings.
3. FAISS retrieves the closest dataset patterns.
4. A relevance check decides whether the match is truly related to the prompt.
5. If the match is relevant, the AI uses the dataset pattern as grounding context.
6. If no close match exists, the AI generates a new flat crochet pattern using object decomposition and crochet construction logic.

## Run Locally

Install requirements:

```bash
pip install -r requirements.txt
```

Start the Flask app:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Optional Local AI Setup

The app can use Ollama with Llama 3.2 for local generation.

```bash
ollama pull llama3.2
ollama serve
```

You can change the model with:

```powershell
set CROCHET_LLM_MODEL=llama3.2:latest
```

## Optional Diffusion Image Setup

The app includes a diffusion image-generation flow for pattern image prompts. Install the extra packages:

```bash
pip install diffusers accelerate Pillow
```

By default, the app uses:

```text
dg845/tiny-random-stable-diffusion
```

This very small safetensors-based model is better for testing that the diffusion pipeline works on laptops with 16 GB RAM and no NVIDIA CUDA GPU. On AMD Radeon graphics in this Windows/PyTorch setup, image generation will usually run on CPU, so expect slower generation and much lower image quality than a full Stable Diffusion model.

Default image settings are intentionally small:

```text
256 x 256
12 inference steps
```

You can use a local model path or another compatible Stable Diffusion model later:

```powershell
set CROCHET_DIFFUSION_MODEL=C:\path\to\your\stable-diffusion-model
```

You can also tune speed/quality:

```powershell
set CROCHET_IMAGE_SIZE=256
set CROCHET_IMAGE_STEPS=12
```

Generated images are saved into:

```text
dataset/images/generated/
```

## Project Structure

```text
crochet_ai/
  app.py
  ai_engine.py
  requirements.txt
  dataset/
    patterns.json
    images/
  scripts/
    add_pattern.py
    delete_pattern.py
  static/
    styles.css
  templates/
```

## Dataset Notes

The initial dataset contains crochet samples made and photographed by the researcher. Tutorial videos may be used as learning references, but public dataset release should include only original, rewritten, or permission-based pattern entries.

For each contributed pattern, keep source and permission notes where possible.

## Research Direction

This project explores whether RAG and open-source LLMs can improve crochet pattern generation in a niche creative domain. Future work may include a larger dataset, better evaluation with crocheters, saved generated patterns, and image generation.
