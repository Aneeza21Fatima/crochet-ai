import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = BASE_DIR / "dataset" / "patterns.json"

# Load patterns
if not os.path.exists(DATASET_FILE):
    print("Dataset not found!")
    exit()

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    patterns = json.load(file)

if not patterns:
    print("No patterns available.")
    exit()

print("\n=== Crochet Patterns ===\n")

for pattern in patterns:
    print(f"{pattern['id']}. {pattern['title']}")

delete_id = int(input("\nEnter the ID of the pattern to delete: "))

found = False

for pattern in patterns:
    if pattern["id"] == delete_id:
        patterns.remove(pattern)
        found = True
        break

if found:
    # Reassign IDs so they remain sequential
    for i, pattern in enumerate(patterns, start=1):
        pattern["id"] = i

    with open(DATASET_FILE, "w", encoding="utf-8") as file:
        json.dump(patterns, file, indent=4)

    print("Pattern deleted successfully!")
else:
    print("Pattern not found.")
