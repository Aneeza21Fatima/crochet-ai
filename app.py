import json
import os
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from ai_engine import (
    assess_match_relevance,
    generate_ai_pattern,
    get_ai_status,
    is_basic_circle_prompt,
    pattern_text,
    relevant_matches,
    retrieve_patterns,
)
from image_engine import diffusion_status, generate_crochet_image


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_FILE = DATASET_DIR / "patterns.json"
IMAGE_DIR = DATASET_DIR / "images"
GENERATED_IMAGE_DIR = IMAGE_DIR / "generated"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


def load_patterns():
    if not DATASET_FILE.exists():
        return []

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        try:
            return json.load(file)
        except json.JSONDecodeError:
            return []


def save_patterns(patterns):
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = DATASET_FILE.with_suffix(".json.tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(patterns, file, indent=4, ensure_ascii=True)
        file.write("\n")

    os.replace(temp_file, DATASET_FILE)


def next_pattern_id(patterns):
    ids = [pattern.get("id", 0) for pattern in patterns if isinstance(pattern.get("id"), int)]
    return max(ids, default=0) + 1


def split_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def clean_generated_pattern_for_dataset(generated_pattern):
    pattern_steps = generated_pattern.get("pattern", [])

    if not isinstance(pattern_steps, list):
        pattern_steps = [str(pattern_steps)]

    title = str(generated_pattern.get("title", "")).strip()

    if not title or not pattern_steps:
        return None

    tags = generated_pattern.get("tags", [])
    if not isinstance(tags, list):
        tags = []

    category = str(generated_pattern.get("category", "generated")).strip() or "generated"
    tags.extend(["ai generated", category])

    image_path = str(generated_pattern.get("image", "")).strip()
    if not image_path.startswith("images/generated/"):
        image_path = ""

    return {
        "title": title,
        "category": category,
        "difficulty": str(generated_pattern.get("difficulty", "Needs review")).strip() or "Needs review",
        "hook_size": str(generated_pattern.get("hook_size", "")).strip(),
        "yarn_weight": str(generated_pattern.get("yarn_weight", "")).strip(),
        "colors": generated_pattern.get("colors", []),
        "materials": generated_pattern.get("materials", []),
        "tags": sorted({str(tag).strip() for tag in tags if str(tag).strip()}),
        "description": str(generated_pattern.get("description", "")).strip(),
        "pattern": [str(step).strip() for step in pattern_steps if str(step).strip()],
        "finished_size": str(generated_pattern.get("finished_size", "")).strip(),
        "estimated_time": str(generated_pattern.get("estimated_time", "")).strip(),
        "image": image_path,
        "image_prompt": str(generated_pattern.get("image_prompt", "")).strip(),
        "source": str(generated_pattern.get("ai_provider", "AI generated draft")).strip(),
        "permission_note": "AI-generated draft. Review, test, and photograph before public dataset release.",
    }


def image_url(pattern):
    image = pattern.get("image", "")
    if image.startswith("images/"):
        return url_for("dataset_image", filename=image.replace("images/", "", 1))
    return ""


def generated_image_url(image_path):
    if image_path.startswith("images/"):
        return url_for("dataset_image", filename=image_path.replace("images/", "", 1))
    return ""


def categories(patterns):
    return sorted({pattern.get("category", "").strip() for pattern in patterns if pattern.get("category", "").strip()})


def difficulties(patterns):
    return sorted({pattern.get("difficulty", "").strip() for pattern in patterns if pattern.get("difficulty", "").strip()})


def should_retrieve_existing(prompt, matches):
    return assess_match_relevance(prompt, matches)["use_dataset"]

@app.context_processor
def inject_helpers():
    return {"image_url": image_url}


@app.route("/")
def index():
    patterns = load_patterns()
    featured = patterns[:6]
    return render_template("index.html", patterns=featured, pattern_count=len(patterns), result=None, prompt="")


@app.route("/generate", methods=["POST"])
def generate():
    prompt = request.form.get("prompt", "").strip()
    mode = request.form.get("mode", "auto")
    patterns = load_patterns()
    if mode != "retrieve" and is_basic_circle_prompt(prompt):
        matches = []
    else:
        matches = retrieve_patterns(prompt, patterns, limit=4)

    dataset_matches = relevant_matches(prompt, matches)

    if mode == "retrieve" or (mode == "auto" and should_retrieve_existing(prompt, matches)):
        result = {
            "kind": "retrieved",
            "matches": dataset_matches or matches,
            "message": "Closest dataset patterns",
        }
    else:
        generated_pattern = generate_ai_pattern(prompt, dataset_matches)
        if generated_pattern.get("reference_image", "").startswith("images/"):
            generated_pattern["reference_image"] = url_for("dataset_image", filename=generated_pattern["reference_image"].replace("images/", "", 1))

        result = {
            "kind": "generated",
            "pattern": generated_pattern,
            "matches": matches,
            "message": "AI generated pattern",
            "ai_status": get_ai_status(),
        }

    return render_template("index.html", patterns=patterns[:6], pattern_count=len(patterns), result=result, prompt=prompt)


@app.route("/patterns")
def pattern_list():
    patterns = load_patterns()
    selected_category = request.args.get("category", "").strip()
    selected_difficulty = request.args.get("difficulty", "").strip()
    query = request.args.get("q", "").strip()

    visible_patterns = patterns

    if selected_category:
        visible_patterns = [pattern for pattern in visible_patterns if pattern.get("category", "").lower() == selected_category.lower()]

    if selected_difficulty:
        visible_patterns = [pattern for pattern in visible_patterns if pattern.get("difficulty", "").lower() == selected_difficulty.lower()]

    if query:
        ranked = retrieve_patterns(query, visible_patterns, limit=len(visible_patterns))
        ranked_ids = {item["pattern"].get("id") for item in ranked}
        visible_patterns = [item["pattern"] for item in ranked]
        visible_patterns.extend([pattern for pattern in patterns if pattern.get("id") not in ranked_ids and query.lower() in pattern_text(pattern)])

    return render_template(
        "patterns.html",
        patterns=visible_patterns,
        all_categories=categories(patterns),
        all_difficulties=difficulties(patterns),
        selected_category=selected_category,
        selected_difficulty=selected_difficulty,
        query=query,
    )


@app.route("/patterns/<int:pattern_id>")
def pattern_detail(pattern_id):
    patterns = load_patterns()
    pattern = next((item for item in patterns if item.get("id") == pattern_id), None)

    if pattern is None:
        abort(404)

    return render_template("pattern_detail.html", pattern=pattern)


@app.route("/contribute", methods=["GET", "POST"])
def contribute():
    patterns = load_patterns()

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        pattern_steps = [line.strip() for line in request.form.get("pattern", "").splitlines() if line.strip()]

        if not title or not pattern_steps:
            return render_template("contribute.html", error="Title and pattern steps are required.", form=request.form)

        image_path = request.form.get("image_path", "").strip()
        uploaded_image = request.files.get("image_file")

        if uploaded_image and uploaded_image.filename:
            original_name = secure_filename(uploaded_image.filename)
            extension = Path(original_name).suffix.lower()

            if extension not in ALLOWED_IMAGE_EXTENSIONS:
                return render_template("contribute.html", error="Use JPG, JPEG, PNG, or WEBP images.", form=request.form)

            IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            safe_stem = secure_filename(title.lower().replace(" ", "-")) or "pattern"
            filename = f"{next_pattern_id(patterns)}-{safe_stem}{extension}"
            uploaded_image.save(IMAGE_DIR / filename)
            image_path = f"images/{filename}"

        new_pattern = {
            "id": next_pattern_id(patterns),
            "title": title,
            "category": request.form.get("category", "").strip(),
            "difficulty": request.form.get("difficulty", "").strip(),
            "hook_size": request.form.get("hook_size", "").strip(),
            "yarn_weight": request.form.get("yarn_weight", "").strip(),
            "colors": split_csv(request.form.get("colors", "")),
            "materials": split_csv(request.form.get("materials", "")),
            "tags": split_csv(request.form.get("tags", "")),
            "description": request.form.get("description", "").strip(),
            "pattern": pattern_steps,
            "finished_size": request.form.get("finished_size", "").strip(),
            "estimated_time": request.form.get("estimated_time", "").strip(),
            "image": image_path,
            "source": request.form.get("source", "").strip(),
            "permission_note": request.form.get("permission_note", "").strip(),
        }

        patterns.append(new_pattern)
        save_patterns(patterns)

        return redirect(url_for("pattern_detail", pattern_id=new_pattern["id"]))

    return render_template("contribute.html", error="", form={})


@app.route("/generated/save", methods=["POST"])
def save_generated_pattern():
    raw_pattern = request.form.get("pattern_json", "")

    try:
        generated_pattern = json.loads(raw_pattern)
    except json.JSONDecodeError:
        abort(400)

    cleaned_pattern = clean_generated_pattern_for_dataset(generated_pattern)

    if cleaned_pattern is None:
        abort(400)

    patterns = load_patterns()
    cleaned_pattern["id"] = next_pattern_id(patterns)
    patterns.append(cleaned_pattern)
    save_patterns(patterns)

    return redirect(url_for("pattern_detail", pattern_id=cleaned_pattern["id"]))


@app.route("/generated/image", methods=["POST"])
def generate_image_for_generated_pattern():
    raw_pattern = request.form.get("pattern_json", "")

    try:
        generated_pattern = json.loads(raw_pattern)
    except json.JSONDecodeError:
        abort(400)

    image_prompt = generated_pattern.get("image_prompt", "")
    title = generated_pattern.get("title", "crochet image")
    image_result = generate_crochet_image(image_prompt, title, GENERATED_IMAGE_DIR)

    if image_result["ok"]:
        relative_path = f"images/generated/{image_result['filename']}"
        generated_pattern["image"] = relative_path
        generated_pattern["generated_image_url"] = generated_image_url(relative_path)
        image_message = "Diffusion image generated and attached to this draft."
    else:
        image_message = image_result["error"]

    patterns = load_patterns()
    result = {
        "kind": "generated",
        "pattern": generated_pattern,
        "matches": [],
        "message": "AI generated pattern",
        "ai_status": get_ai_status(),
        "image_status": diffusion_status(),
        "image_message": image_message,
        "image_ok": image_result["ok"],
    }

    return render_template("index.html", patterns=patterns[:6], pattern_count=len(patterns), result=result, prompt="")


@app.route("/patterns/<int:pattern_id>/image", methods=["POST"])
def generate_image_for_pattern(pattern_id):
    patterns = load_patterns()
    pattern = next((item for item in patterns if item.get("id") == pattern_id), None)

    if pattern is None:
        abort(404)

    image_prompt = pattern.get("image_prompt", "")
    if not image_prompt:
        image_prompt = f"High quality product photo of a flat handmade crochet {pattern.get('title', 'pattern')}, clearly visible stitches, centered on a plain light background, no text, no watermark."

    image_result = generate_crochet_image(image_prompt, pattern.get("title", "crochet image"), GENERATED_IMAGE_DIR)

    if image_result["ok"]:
        pattern["image"] = f"images/generated/{image_result['filename']}"
        pattern["image_prompt"] = image_prompt
        save_patterns(patterns)
        return redirect(url_for("pattern_detail", pattern_id=pattern_id))

    return render_template("pattern_detail.html", pattern=pattern, image_error=image_result["error"], image_status=diffusion_status())


@app.route("/dataset-images/<path:filename>")
def dataset_image(filename):
    return send_from_directory(IMAGE_DIR, filename)


@app.route("/ai-status")
def ai_status():
    status = get_ai_status()
    status["diffusion"] = diffusion_status()
    return status


if __name__ == "__main__":
    app.run(debug=True)
