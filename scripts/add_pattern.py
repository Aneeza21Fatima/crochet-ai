import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = BASE_DIR / "dataset" / "patterns.json"

# Load existing patterns
if os.path.exists(DATASET_FILE):
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        try:
            patterns = json.load(file)
        except json.JSONDecodeError:
            patterns = []
else:
    patterns = []

next_id = max((pattern.get("id", 0) for pattern in patterns), default=0) + 1

print("\n=== Add New Crochet Pattern ===\n")

title = input("Title: ")
category = input("Category: ")
difficulty = input("Difficulty (Beginner/Intermediate/Advanced): ")
hook_size = input("Hook Size (e.g. 3.5 mm): ")
yarn_weight = input("Yarn Weight: ")

colors = input("Colors (comma separated): ").split(",")

materials = input("Materials (comma separated): ").split(",")

tags = input("Tags (comma separated): ").split(",")

description = input("Description: ")

print("\nEnter the crochet pattern.")
print("Type one step at a time.")
print("Press Enter on an empty line when finished.\n")

pattern = []

while True:
    step = input(f"Step {len(pattern)+1}: ")
    if step == "":
        break
    pattern.append(step)

finished_size = input("\nFinished Size: ")
estimated_time = input("Estimated Time: ")

image = input("Image filename (example: sunflower.jpg): ")

new_pattern = {
    "id": next_id,
    "title": title,
    "category": category,
    "difficulty": difficulty,
    "hook_size": hook_size,
    "yarn_weight": yarn_weight,
    "colors": [c.strip() for c in colors],
    "materials": [m.strip() for m in materials],
    "tags": [t.strip() for t in tags],
    "description": description,
    "pattern": pattern,
    "finished_size": finished_size,
    "estimated_time": estimated_time,
    "image": f"images/{image}"
}

patterns.append(new_pattern)

with open(DATASET_FILE, "w", encoding="utf-8") as file:
    json.dump(patterns, file, indent=4)
    file.write("\n")

print("\nPattern added successfully!")
