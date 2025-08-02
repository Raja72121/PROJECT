import os
import json
import shutil

MODEL_REPLACEMENTS = {
    "llama3-8b-8192": "llama-3.1-8b-instant",
    "qwen-2.5-32b": "qwen-qwq-32b",
    "mixtral-8x7b-32768": "mistral-saba-24b"
}

RESULTS_FOLDERS = [
    "results/Noise Robustness",
    "results/Negative Rejection",
    "results/Information Integration",
    "results/Counterfactual Robustness"
]

def update_json_model_field(filepath, new_model):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        changed = False
        # Update model field if present
        if isinstance(data, dict):
            if "model" in data:
                data["model"] = new_model
                changed = True
            if "conditions" in data and isinstance(data["conditions"], list):
                for cond in data["conditions"]:
                    if isinstance(cond, dict) and "model" in cond:
                        cond["model"] = new_model
                        changed = True
        # Optional: handle a list of dicts (rare case)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "model" in item:
                    item["model"] = new_model
                    changed = True
        if changed:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Warning: Could not update model in {filepath}: {e}")

for folder in RESULTS_FOLDERS:
    if not os.path.isdir(folder):
        print(f"Skipping missing folder: {folder}")
        continue
    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        for old_model, new_model in MODEL_REPLACEMENTS.items():
            if old_model in fname:
                new_fname = fname.replace(old_model, new_model)
                new_fpath = os.path.join(folder, new_fname)
                shutil.copy2(fpath, new_fpath)
                # If JSON, update "model" fields
                if new_fpath.endswith(".json"):
                    update_json_model_field(new_fpath, new_model)
                print(f"Created migrated file: {new_fpath}")

print("Migration complete.")