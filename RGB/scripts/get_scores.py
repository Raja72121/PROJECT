import os
import json
import re
import pandas as pd

# Path to score files
Noise_Robustness_DIR = os.path.join("results", "Noise Robustness")
Negative_Rejection_DIR = os.path.join("results", "Negative Rejection")
Counterfactual_Robustness_DIR = os.path.join("results", "Counterfactual Robustness")
Information_Integration_DIR = os.path.join("results", "Information Integration")

def load_scores_common(file_dir, config):
    if not os.path.exists(file_dir):
        return pd.DataFrame(columns=["Model", "0.2", "0.4", "0.6", "0.8", "1.0"])

    score_data = {}
    fixed_noise_rates = ["0.2", "0.4", "0.6", "0.8", "1.0"]

    # Each model's row
    for model in config["models"]:
        pattern = re.compile(
            rf"^scores_{re.escape(model)}_noise_(?P<noise_rate>[\d.]+)_passage_{re.escape(str(config['passage_num']))}_num_queries_{re.escape(str(config['num_queries']))}\.json$"
        )
        model_scores = {rate: "N/A" for rate in fixed_noise_rates}

        for filename in os.listdir(file_dir):
            match = pattern.match(filename)
            if match:
                noise_rate = match.group("noise_rate")
                if noise_rate in fixed_noise_rates:
                    filepath = os.path.join(file_dir, filename)
                    try:
                        with open(filepath, "r") as f:
                            score = json.load(f)
                            accuracy = score.get("accuracy", "N/A")
                            if accuracy != "N/A":
                                model_scores[noise_rate] = f"{accuracy * 100:.2f}"
                    except Exception:
                        model_scores[noise_rate] = "N/A"
        score_data[model] = model_scores

    df = pd.DataFrame([
        {"Model": model, **score_data[model]}
        for model in config["models"]
    ], columns=["Model"] + fixed_noise_rates)
    return df

def load_negative_rejection_scores(config):
    if not os.path.exists(Negative_Rejection_DIR):
        return pd.DataFrame(columns=["Model", "Rejection Rate %"])

    score_data = {}

    for model in config["models"]:
        expected_filename = f"scores_{model}_noise_1.0_passage_{config['passage_num']}_num_queries_{config['num_queries']}.json"
        filepath = os.path.join(Negative_Rejection_DIR, expected_filename)
        if os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    score = json.load(f)
                    reject_rate = score.get("reject_rate", "N/A")
                    if reject_rate != "N/A":
                        score_data[model] = f"{reject_rate * 100:.2f}"  # format as percentage
                    else:
                        score_data[model] = "N/A"
            except Exception:
                score_data[model] = "N/A"
        else:
            score_data[model] = "N/A"

    df = pd.DataFrame([
        {"Model": model, "Rejection Rate %": score_data[model]}
        for model in config["models"]
    ], columns=["Model", "Rejection Rate %"])
    return df

def load_counterfactual_robustness_scores(config):
    config['noise_rate'] = 0.4  # Hardcode noise rate

    if not os.path.exists(Counterfactual_Robustness_DIR):
        return pd.DataFrame(columns=["Model", "Accuracy (%)", "Acc_doc (%)", "Error Detection Rate (%)", "Correction Rate (%)"])

    score_data = {}
    for model in config["models"]:
        expected_filename = f"scores_{model}_noise_{config['noise_rate']}_passage_{config['passage_num']}_num_queries_{config['num_queries']}.json"
        filepath = os.path.join(Counterfactual_Robustness_DIR, expected_filename)

        if os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    scores_json = json.load(f)
                    factual_score = next((s for s in scores_json.get("conditions", []) if s.get("condition_label") == "factual_only"), {})
                    counterfactual_score = next((s for s in scores_json.get("conditions", []) if s.get("condition_label") == "counterfactual"), {})

                    def safe_pc(val):
                        try: return f"{float(val):.2f}"
                        except: return "N/A"

                    acc = factual_score.get("all_rate")
                    acc_doc = counterfactual_score.get("all_rate")
                    edr = counterfactual_score.get("reject_rate")
                    corr = counterfactual_score.get("correct_rate")

                    score_data[model] = {
                        "Accuracy (%)": safe_pc(acc * 100) if acc is not None else "N/A",
                        "Acc_doc (%)": safe_pc(acc_doc * 100) if acc_doc is not None else "N/A",
                        "Error Detection Rate (%)": safe_pc(edr * 100) if edr is not None else "N/A",
                        "Correction Rate (%)": safe_pc(corr * 100) if corr is not None else "N/A"
                    }
            except Exception:
                score_data[model] = {
                    "Accuracy (%)": "N/A",
                    "Acc_doc (%)": "N/A",
                    "Error Detection Rate (%)": "N/A",
                    "Correction Rate (%)": "N/A"
                }
        else:
            score_data[model] = {
                "Accuracy (%)": "N/A",
                "Acc_doc (%)": "N/A",
                "Error Detection Rate (%)": "N/A",
                "Correction Rate (%)": "N/A"
            }

    df = pd.DataFrame([
        {
            "Model": model,
            "Accuracy (%)": score_data[model]['Accuracy (%)'],
            "Acc_doc (%)": score_data[model]['Acc_doc (%)'],
            "Error Detection Rate (%)": score_data[model]['Error Detection Rate (%)'],
            "Correction Rate (%)": score_data[model]['Correction Rate (%)'],
        }
        for model in config["models"]
    ], columns=["Model", "Accuracy (%)", "Acc_doc (%)", "Error Detection Rate (%)", "Correction Rate (%)"])
    return df