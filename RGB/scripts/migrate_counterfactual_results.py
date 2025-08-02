import os
import json
import shutil

# Deprecated --> new model mappings
MODEL_REPLACEMENTS = {
    "llama3-8b-8192": "llama-3.1-8b-instant",
    "qwen-2.5-32b": "qwen-qwq-32b",
    "mixtral-8x7b-32768": "mistral-saba-24b"
}

RESULTS_DIR = "results/Counterfactual Robustness"
migrated_files = []
skipped_files = []

for fname in os.listdir(RESULTS_DIR):
    if not fname.startswith("scores_") or not fname.endswith(".json"):
        continue

    old_model = None
    for om in MODEL_REPLACEMENTS:
        if om in fname:
            old_model = om
            break
    if not old_model:
        skipped_files.append(fname)
        continue

    new_model = MODEL_REPLACEMENTS[old_model]
    old_fpath = os.path.join(RESULTS_DIR, fname)
    new_fname = fname.replace(old_model, new_model)
    new_fpath = os.path.join(RESULTS_DIR, new_fname)

    try:
        with open(old_fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Skipping {fname}: {e}")
        continue

    # -- Migration: convert to new format if needed --
    if "conditions" not in data or not isinstance(data.get("conditions"), list):
        # Map noise_rate/filename to condition label as best as we can
        noise_rate = data.get("noise_rate", None)
        if noise_rate == 0.0 or "0.0" in fname:
            label = "factual_only"
        elif noise_rate == 0.4 or "0.4" in fname:
            label = "counterfactual"
        else:
            label = "unknown"
        migrated = {
            "conditions": [
                {**data, "condition_label": label, "model": new_model}
            ]
        }
    else:
        migrated = data.copy()
        # Update model field for each condition
        for cond in migrated["conditions"]:
            cond["model"] = new_model

    # Also update model at root if present
    if isinstance(migrated, dict) and "model" in migrated:
        migrated["model"] = new_model

    # Backup if a file will be overwritten
    if os.path.exists(new_fpath):
        shutil.copy2(new_fpath, new_fpath + ".bak")
        print(f"Backup created: {new_fpath}.bak")

    with open(new_fpath, "w", encoding="utf-8") as f:
        json.dump(migrated, f, ensure_ascii=False, indent=4)

    print(f"Created migrated file: {new_fname}")
    migrated_files.append(new_fname)

print("Migration complete.")
if migrated_files:
    print(f"Migrated files ({len(migrated_files)}):")
    for mf in migrated_files:
        print("  ", mf)
if skipped_files:
    print(f"Skipped (no model match) ({len(skipped_files)}):")
    for sf in skipped_files:
        print("  ", sf)