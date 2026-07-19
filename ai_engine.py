import json
import math
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

DEFAULT_EMBEDDING_MODEL = os.getenv("CROCHET_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_LLM_MODEL = os.getenv("CROCHET_LLM_MODEL", "llama3.2:latest")
DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

_RAG_CACHE = {}
_LAST_RAG_BACKEND = "not initialized"
_LAST_LLM_ERROR = ""

COMMON_PROMPT_WORDS = {
    "a",
    "an",
    "and",
    "applique",
    "beginner",
    "big",
    "crochet",
    "easy",
    "flat",
    "for",
    "generate",
    "give",
    "i",
    "intermediate",
    "large",
    "make",
    "me",
    "mini",
    "pattern",
    "please",
    "simple",
    "small",
    "the",
    "tiny",
    "with",
}

CROCHET_CONSTRUCTION_GUIDE = """
Crochet construction guide for unknown flat objects:
- First identify the object's visible parts, then simplify them into flat crochet parts.
- Use round pieces for heads, centers, wheels, bells, moons, fruits, and other circular parts.
- Use ovals for bodies, petals, leaves, wings, handles, and long rounded parts.
- Use triangles or pointed rows for ears, crowns, leaves, arrows, stars, and sharp tips.
- Use rectangles or rows for stems, handles, straps, bars, and straight parts.
- Use shell stitches or repeated dc/tc groups for fans, scallops, flared edges, petals, and decorative borders.
- Use chains, slip stitches, or surface slip stitches for outlines, veins, antennae, strings, and thin details.
- For animals or complex objects, make a simplified flat applique from separate parts and sew them together.
- Do not turn every object into a circle. Choose the construction that matches the silhouette.
- For leaf, petal, feather, flame, teardrop, and wing shapes: start with a foundation chain, work up one side with slst/sc/hdc/dc/tc increasing toward the middle, make a pointed tip, then mirror the stitches down the other side.
- For bell, mushroom, umbrella, or dome shapes: make a rounded top, increase toward a wider lower edge, and add a scallop/shell border if useful.
- For fan, shell, rainbow, or semicircle shapes: start from a small base and expand outward with repeated dc/tc shell groups.
- For flat applique patterns, avoid 3D tube construction unless the user asks for amigurumi or stuffed crochet.
- Keep the design flat. Use clear rows/rounds, stitch abbreviations, stitch counts when useful, and no vague steps like "shape nicely".
- If the dataset has no close match, generate a fresh pattern from object decomposition and crochet construction logic.
""".strip()


def pattern_text(pattern):
    parts = [
        pattern.get("title", ""),
        pattern.get("category", ""),
        pattern.get("difficulty", ""),
        pattern.get("hook_size", ""),
        pattern.get("yarn_weight", ""),
        pattern.get("description", ""),
        " ".join(pattern.get("colors", [])),
        " ".join(pattern.get("materials", [])),
        " ".join(pattern.get("tags", [])),
        " ".join(pattern.get("pattern", [])),
    ]
    return " ".join(parts).lower()


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def dataset_signature(patterns):
    ids = [str(pattern.get("id", "")) for pattern in patterns]
    text_length = sum(len(pattern_text(pattern)) for pattern in patterns)
    return f"{len(patterns)}:{','.join(ids)}:{text_length}"


def retrieve_patterns(prompt, patterns, limit=4):
    if not prompt.strip() or not patterns:
        return []

    for retriever in (retrieve_with_faiss, retrieve_with_tfidf, retrieve_with_lexical_score):
        try:
            matches = retriever(prompt, patterns, limit)
            if matches:
                return matches
        except Exception as exc:
            global _LAST_RAG_BACKEND
            _LAST_RAG_BACKEND = f"{retriever.__name__} failed: {exc}"

    return []


def important_prompt_terms(prompt):
    terms = []
    for term in tokenize(prompt):
        normalized = singularize(term)
        if len(normalized) < 3 or normalized in COMMON_PROMPT_WORDS:
            continue
        terms.append(normalized)
    return set(terms)


def singularize(term):
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("es"):
        return term[:-2]
    if len(term) > 3 and term.endswith("s"):
        return term[:-1]
    return term


def pattern_identity_terms(pattern):
    identity_text = " ".join(
        [
            pattern.get("title", ""),
            pattern.get("category", ""),
            pattern.get("description", ""),
            " ".join(pattern.get("tags", [])),
        ]
    )
    return {singularize(term) for term in tokenize(identity_text)}


def assess_match_relevance(prompt, matches):
    if not matches:
        return {
            "use_dataset": False,
            "reason": "No dataset matches were retrieved.",
            "prompt_terms": [],
            "top_score": 0,
        }

    top_match = matches[0]
    top_score = float(top_match.get("score", 0))
    prompt_terms = important_prompt_terms(prompt)
    top_terms = pattern_identity_terms(top_match["pattern"])
    overlap = sorted(prompt_terms.intersection(top_terms))

    if not prompt_terms:
        return {
            "use_dataset": top_score >= 0.35,
            "reason": "Prompt has no strong object word, so score decides relevance.",
            "prompt_terms": [],
            "overlap": [],
            "top_score": top_score,
        }

    if overlap and top_score >= 0.28:
        return {
            "use_dataset": True,
            "reason": "Top dataset match shares the user's main object words.",
            "prompt_terms": sorted(prompt_terms),
            "overlap": overlap,
            "top_score": top_score,
        }

    if top_score >= 0.62:
        return {
            "use_dataset": True,
            "reason": "Top dataset match is semantically strong even without exact wording.",
            "prompt_terms": sorted(prompt_terms),
            "overlap": overlap,
            "top_score": top_score,
        }

    return {
        "use_dataset": False,
        "reason": "Retrieved patterns are only weakly related to the requested object.",
        "prompt_terms": sorted(prompt_terms),
        "overlap": overlap,
        "top_score": top_score,
    }


def relevant_matches(prompt, matches):
    relevance = assess_match_relevance(prompt, matches)
    if not relevance["use_dataset"]:
        return []

    prompt_terms = set(relevance.get("prompt_terms", []))
    top_score = max(float(matches[0].get("score", 0)), 0.001)
    filtered = []

    for match in matches:
        score = float(match.get("score", 0))
        overlap = prompt_terms.intersection(pattern_identity_terms(match["pattern"]))
        if score >= top_score * 0.72 or overlap:
            filtered.append(match)

    return filtered[:3]


def retrieve_with_faiss(prompt, patterns, limit):
    global _LAST_RAG_BACKEND

    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    signature = dataset_signature(patterns)
    cache_key = ("faiss", DEFAULT_EMBEDDING_MODEL, signature)
    cache = _RAG_CACHE.get(cache_key)

    if cache is None:
        model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, local_files_only=True)
        documents = [pattern_text(pattern) for pattern in patterns]
        embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.asarray(embeddings, dtype="float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        cache = {"model": model, "index": index}
        _RAG_CACHE.clear()
        _RAG_CACHE[cache_key] = cache

    query_embedding = cache["model"].encode([prompt], normalize_embeddings=True, show_progress_bar=False)
    query_embedding = np.asarray(query_embedding, dtype="float32")
    scores, indices = cache["index"].search(query_embedding, min(limit, len(patterns)))

    _LAST_RAG_BACKEND = f"FAISS + {DEFAULT_EMBEDDING_MODEL}"
    return [
        {"score": round(float(score), 3), "pattern": patterns[int(index)], "backend": _LAST_RAG_BACKEND}
        for score, index in zip(scores[0], indices[0])
        if int(index) >= 0
    ]


def retrieve_with_tfidf(prompt, patterns, limit):
    global _LAST_RAG_BACKEND

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    documents = [pattern_text(pattern) for pattern in patterns]
    matrix = TfidfVectorizer(stop_words="english").fit_transform(documents + [prompt])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = sorted(enumerate(similarities), key=lambda item: item[1], reverse=True)

    _LAST_RAG_BACKEND = "TF-IDF fallback"
    return [
        {"score": round(float(score), 3), "pattern": patterns[index], "backend": _LAST_RAG_BACKEND}
        for index, score in ranked[:limit]
        if score > 0
    ]


def retrieve_with_lexical_score(prompt, patterns, limit):
    global _LAST_RAG_BACKEND

    query_terms = tokenize(prompt)
    if not query_terms:
        return []

    documents = [tokenize(pattern_text(pattern)) for pattern in patterns]
    document_count = max(len(documents), 1)
    document_frequency = Counter()

    for tokens in documents:
        document_frequency.update(set(tokens))

    query_counter = Counter(query_terms)
    scored = []

    for pattern, tokens in zip(patterns, documents):
        if not tokens:
            continue

        term_counter = Counter(tokens)
        score = 0.0

        for term, query_weight in query_counter.items():
            if term not in term_counter:
                continue

            term_frequency = term_counter[term] / len(tokens)
            inverse_document_frequency = math.log((document_count + 1) / (document_frequency[term] + 1)) + 1
            score += query_weight * term_frequency * inverse_document_frequency

        tag_bonus = sum(1 for tag in pattern.get("tags", []) if any(term in tag.lower() for term in query_terms))
        title_bonus = sum(1 for term in query_terms if term in pattern.get("title", "").lower())
        score += (tag_bonus * 0.08) + (title_bonus * 0.12)

        if score > 0:
            scored.append((score, pattern))

    scored.sort(key=lambda item: item[0], reverse=True)
    _LAST_RAG_BACKEND = "lexical fallback"
    return [{"score": round(score, 3), "pattern": pattern, "backend": _LAST_RAG_BACKEND} for score, pattern in scored[:limit]]


def generate_ai_pattern(prompt, matches):
    if is_basic_circle_prompt(prompt):
        circle_pattern = generate_local_draft(prompt, matches)
        circle_pattern["ai_provider"] = "Crochet circle template"
        circle_pattern["source_note"] = "Generated from a reliable flat-circle crochet formula for simple circle prompts."
        circle_pattern["image_prompt"] = build_image_prompt(circle_pattern, prompt)
        return circle_pattern

    if is_basic_leaf_prompt(prompt):
        leaf_pattern = generate_leaf_template(prompt)
        leaf_pattern["image_prompt"] = build_image_prompt(leaf_pattern, prompt)
        return leaf_pattern

    llm_pattern = generate_with_ollama(prompt, matches)
    if llm_pattern:
        llm_pattern["image_prompt"] = build_image_prompt(llm_pattern, prompt)
        return llm_pattern

    fallback = generate_local_draft(prompt, matches)
    fallback["image_prompt"] = build_image_prompt(fallback, prompt)
    return fallback


def is_basic_circle_prompt(prompt):
    cleaned = re.sub(r"[^a-z0-9 ]", " ", prompt.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in {"circle", "crochet circle", "flat circle", "round circle", "simple circle"}


def is_basic_leaf_prompt(prompt):
    terms = important_prompt_terms(prompt)
    return terms == {"leaf"} or terms == {"leave"}


def generate_leaf_template(prompt):
    return {
        "title": title_from_prompt(prompt),
        "category": "leaf",
        "difficulty": "Beginner",
        "hook_size": "3.5mm",
        "yarn_weight": "4 ply thin",
        "colors": ["green"],
        "materials": ["green yarn", "3.5mm hook", "needle", "scissors"],
        "description": f"Flat crochet leaf pattern generated from construction rules for: {prompt}",
        "pattern": [
            "Ch 12 to make the leaf foundation.",
            "Working into the 2nd ch from hook: slst, sc, hdc, dc, tc, tc, dc, hdc, sc, slst.",
            "Ch 2 at the end to form the pointed leaf tip.",
            "Continue down the other side of the foundation chain: slst, sc, hdc, dc, tc, tc, dc, hdc, sc, slst.",
            "Slst into the base of the leaf to close the shape.",
            "For the center vein, ch 10 loosely or surface slst from the base to the tip, then fasten off.",
            "Weave in ends and block gently so the leaf lies flat.",
        ],
        "finished_size": "small",
        "estimated_time": "10-15 minutes",
        "reference_image": "",
        "ai_provider": "Crochet construction template",
        "source_note": "Generated from a reliable flat-leaf construction formula because no close dataset match was found.",
    }


def generate_with_ollama(prompt, matches):
    global _LAST_LLM_ERROR

    if not ollama_is_reachable():
        _LAST_LLM_ERROR = f"No Ollama server reachable at {DEFAULT_OLLAMA_HOST}"
        return None

    context = []
    for item in matches[:2]:
        pattern = item["pattern"]
        context.append(
            {
                "title": pattern.get("title", ""),
                "category": pattern.get("category", ""),
                "difficulty": pattern.get("difficulty", ""),
                "hook_size": pattern.get("hook_size", ""),
                "yarn_weight": pattern.get("yarn_weight", ""),
                "colors": pattern.get("colors", []),
                "materials": pattern.get("materials", []),
                "description": pattern.get("description", ""),
                "pattern": pattern.get("pattern", [])[:5],
                "finished_size": pattern.get("finished_size", ""),
                "estimated_time": pattern.get("estimated_time", ""),
            }
        )

    if matches:
        dataset_instruction = "Relevant retrieved dataset patterns are provided. Use them as grounding context, but adapt them to the user's requested object."
        source_note = "Generated by Llama 3 through Ollama using relevant retrieved dataset context. Review and test before publishing."
    else:
        dataset_instruction = "No close dataset pattern was found. Generate a fresh pattern using object decomposition and crochet construction rules."
        source_note = "Generated by Llama 3 through Ollama without a close dataset match, using object decomposition and crochet construction rules. Review and test before publishing."

    system_prompt = (
        "You are a crochet pattern generator for flat crochet applique designs. "
        f"{dataset_instruction} "
        "Before writing the pattern, internally identify the object's visible parts and map each part to basic flat crochet construction. "
        f"{CROCHET_CONSTRUCTION_GUIDE} "
        "Return only valid JSON with these keys: title, category, difficulty, hook_size, "
        "yarn_weight, colors, materials, description, pattern, finished_size, estimated_time. "
        "The pattern key must be a list of clear, specific crochet steps using standard abbreviations."
    )
    user_prompt = (
        f"User prompt: {prompt}\n\n"
        f"Construction hint for this prompt: {construction_hint_for_prompt(prompt)}\n\n"
        f"Retrieved crochet patterns:\n{json.dumps(context, indent=2)}"
    )

    body = json.dumps(
        {
            "model": DEFAULT_LLM_MODEL,
            "prompt": f"{system_prompt}\n\n{user_prompt}",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.35, "top_p": 0.9, "num_predict": 700},
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{DEFAULT_OLLAMA_HOST}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
            generated_text = payload.get("response", "")
            pattern = parse_json_object(generated_text)
            pattern = normalize_generated_pattern(pattern, prompt, matches)
            pattern["ai_provider"] = f"Ollama {DEFAULT_LLM_MODEL}"
            pattern["source_note"] = source_note
            _LAST_LLM_ERROR = ""
            return pattern
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        _LAST_LLM_ERROR = str(exc)
        return None


def ollama_is_reachable():
    parsed = urllib.parse.urlparse(DEFAULT_OLLAMA_HOST)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        with socket.create_connection((host, port), timeout=0.8):
            return True
    except OSError:
        return False


def parse_json_object(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def construction_hint_for_prompt(prompt):
    terms = important_prompt_terms(prompt)

    if {"leaf", "petal", "feather", "wing"}.intersection(terms):
        return "Use a foundation chain, mirror stitch heights on both sides, and add a center vein or outline. Do not use circle rounds."

    if "bell" in terms:
        return "Make a flat bell applique: rounded dome top, body worked in rows that widen toward the lower edge, scallop/shell border at the bottom, small chain loop or clapper detail. Avoid tube/decrease construction."

    if {"fan", "shell", "rainbow"}.intersection(terms):
        return "Start from a small base or ring and expand outward using repeated dc/tc shell groups and chain spaces to create a spreading semicircle."

    if {"cat", "dog", "bear", "rabbit", "animal"}.intersection(terms):
        return "Break the animal into flat applique parts: round/oval head or body, triangle ears, small circles/ovals for muzzle or paws, chains or embroidery for whiskers and details."

    if {"flower", "sunflower", "daisy"}.intersection(terms):
        return "Use a round center and repeated petals. Petals can use sc/hdc/dc/tc mirrored stitches or shell groups."

    return "Break the object into simple flat shapes first, then write the stitches for each part and assembly details."


def normalize_generated_pattern(pattern, prompt, matches):
    if not isinstance(pattern, dict):
        raise ValueError("LLM returned a non-object response")

    base = matches[0]["pattern"] if matches else {}
    normalized = {
        "title": str(pattern.get("title") or title_from_prompt(prompt)),
        "category": str(pattern.get("category") or infer_category(prompt, matches)),
        "difficulty": str(pattern.get("difficulty") or base.get("difficulty", "Beginner")),
        "hook_size": str(pattern.get("hook_size") or base.get("hook_size", "3.5mm")),
        "yarn_weight": str(pattern.get("yarn_weight") or base.get("yarn_weight", "4 ply thin")),
        "colors": list_or_csv(pattern.get("colors") or base.get("colors", ["color of your choice"])),
        "materials": list_or_csv(pattern.get("materials") or ["yarn", "hook", "needle", "scissors"]),
        "description": str(pattern.get("description") or f"Flat crochet pattern generated from: {prompt}"),
        "pattern": list_or_csv(pattern.get("pattern")),
        "finished_size": str(pattern.get("finished_size") or base.get("finished_size", "small to medium")),
        "estimated_time": str(pattern.get("estimated_time") or base.get("estimated_time", "20-40 minutes")),
        "reference_image": base.get("image", ""),
    }

    if not normalized["pattern"]:
        raise ValueError("LLM returned no pattern steps")

    return normalized


def list_or_csv(value):
    if isinstance(value, list):
        cleaned = []
        for item in value:
            if isinstance(item, dict):
                item = " ".join(str(part) for part in item.values())
            if str(item).strip():
                cleaned.append(str(item).strip())
        return cleaned
    if isinstance(value, str):
        return [item.strip() for item in re.split(r"[\n,]+", value) if item.strip()]
    return []


def infer_category(prompt, matches):
    prompt_lower = prompt.lower()
    known_categories = ["alphabet", "granny square", "coaster", "flower", "circle", "round", "shapes", "heart", "star", "snowflake"]

    for category in known_categories:
        if category in prompt_lower:
            return category

    if matches:
        return matches[0]["pattern"].get("category", "flat crochet")

    return "flat crochet"


def title_from_prompt(prompt):
    title_words = re.sub(r"[^a-zA-Z0-9 ]", " ", prompt).strip().title()
    return title_words if title_words else "Custom Crochet Pattern"


def generate_local_draft(prompt, matches):
    base = matches[0]["pattern"] if matches else {}
    category = infer_category(prompt, matches)
    title = title_from_prompt(prompt)
    hook_size = base.get("hook_size", "3.5mm")
    yarn_weight = base.get("yarn_weight", "4 ply thin")
    colors = base.get("colors", ["color of your choice"])
    difficulty = base.get("difficulty", "Beginner")

    retrieved_steps = base.get("pattern", [])
    first_step = retrieved_steps[0] if retrieved_steps else "make a magic ring"
    second_step = retrieved_steps[1] if len(retrieved_steps) > 1 else "work evenly around the center using double crochet stitches"

    steps = [
        f"Plan a flat {category} design inspired by: {prompt}.",
        first_step,
        second_step,
        "Shape the edges slowly, checking that the piece stays flat after each round or row.",
        "Fasten off, weave in the ends, and block lightly so the final shape is clear.",
    ]

    prompt_lower = prompt.lower()

    if "letter" in prompt_lower or "alphabet" in category.lower():
        steps = [
            "Chain a foundation long enough for the main letter stroke.",
            "Work double crochet across the chain to build the first stroke.",
            "Use slip stitches to move into position, then chain for the crossing or curved section.",
            "Work short rows until the letter shape is readable and flat.",
            "Fasten off and sew loose ends neatly on the back side.",
        ]
    elif "circle" in prompt_lower or "round" in prompt_lower:
        category = "circle"
        steps = [
            "Make a magic ring and chain 2.",
            "Round 1: Work 12 dc into the magic ring, pull the ring closed, and slst into the first dc.",
            "Round 2: Chain 2, work 2 dc into each stitch around, then slst to close. {24 dc}",
            "Round 3: Chain 2, repeat [2 dc in next stitch, 1 dc in next stitch] around, then slst to close. {36 dc}",
            "Round 4: Chain 2, repeat [2 dc in next stitch, 1 dc in each of next 2 stitches] around, then slst to close. {48 dc}",
            "Fasten off and block the circle flat so the edges sit smoothly.",
        ]
    elif "square" in category.lower():
        steps = [
            "Make a magic ring and chain 2.",
            "Work 3 double crochet, chain 2, repeated 4 times into the ring to form corners.",
            "For each new round, work corner groups into chain spaces and straight groups along each side.",
            "Continue until the square reaches the desired size.",
            "Slip stitch to close, fasten off, and block the square flat.",
        ]

    return {
        "title": title,
        "category": category,
        "difficulty": difficulty,
        "hook_size": hook_size,
        "yarn_weight": yarn_weight,
        "colors": colors,
        "materials": ["yarn", hook_size + " hook" if "hook" not in hook_size.lower() else hook_size, "needle", "scissors"],
        "description": f"Draft flat crochet pattern generated from the prompt: {prompt}",
        "pattern": steps,
        "finished_size": base.get("finished_size", "small to medium"),
        "estimated_time": base.get("estimated_time", "20-40 minutes"),
        "reference_image": base.get("image", ""),
        "ai_provider": "Local fallback generator",
        "source_note": "Generated with the local fallback because no Llama 3/Ollama server is available yet.",
    }


def build_image_prompt(pattern, prompt):
    colors = ", ".join(pattern.get("colors", [])) or "soft handmade colors"
    return (
        f"High quality product photo of a flat handmade crochet {pattern.get('category', 'design')} "
        f"inspired by '{prompt}', {colors} yarn, clearly visible stitches, centered on a plain light background, "
        "realistic texture, no hands, no text, no watermark."
    )


def get_ai_status():
    return {
        "rag_backend": _LAST_RAG_BACKEND,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "llm_model": DEFAULT_LLM_MODEL,
        "ollama_host": DEFAULT_OLLAMA_HOST,
        "llm_ready": _LAST_LLM_ERROR == "",
        "llm_error": _LAST_LLM_ERROR,
        "image_generation": "not configured",
    }
