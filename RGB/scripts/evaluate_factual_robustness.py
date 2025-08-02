import os
import json
import tqdm
import logging
from scripts.get_prediction_file import get_prediction_file
from scripts.groq_client import GroqClient
from scripts.helper import (
    adaptive_delay, ensure_directory_exists, load_used_data, update_config
)
from scripts.prompt import get_factual_prompt

def find_existing_prediction_file(base_path, prefix, extension_part):
    """
    Attempts to find a file with the required config in the specified folder.
    Tries both 'prediction_' and 'output_' prefixes.
    Returns the full path if found, else None.
    """
    for try_prefix in ['output_', 'prediction_']:
        filename = os.path.join(base_path, f"{try_prefix}{prefix}{extension_part}.json")
        if os.path.exists(filename):
            logging.info(f"[find_existing_prediction_file] Found file: {filename}")
            return filename
    # Search for a best match (with any prefix) if exact not found
    for fname in os.listdir(base_path):
        if fname.endswith('.json') and prefix in fname and extension_part in fname:
            fpath = os.path.join(base_path, fname)
            logging.warning(f"[find_existing_prediction_file] Fuzzy found: {fpath}")
            return fpath
    logging.error(f"[find_existing_prediction_file] No matching prediction/output file with prefix/config: {prefix}{extension_part}")
    return None

def evaluate_factual_robustness(config):
    """
    Evaluates factual robustness (Counterfactual Robustness) for a given model,
    robust to filename prefix/config mismatches.
    """
    modelname = config.get('model_name')
    if modelname not in config['models']:
        logging.warning(f"Skipping unknown model: {modelname}")
        return

    model = GroqClient(modelname)
    conditions = [
        {"correct_rate": 1.0, "noise_rate": 0.2, "label": "factual_only"},
        {"correct_rate": 0.0, "noise_rate": 0.4, "label": "counterfactual"}
    ]
    base_path = os.path.join("results", "Counterfactual Robustness")
    ensure_directory_exists(base_path)
    result_file = os.path.join(base_path, f"scores_{config['output_file_extension']}.json")
    ensure_directory_exists(result_file)
    final_scores = {"conditions": []}

    def process_query(model, data, used_data, output_file):
        data_id = str(data['id'])
        cached = used_data.get(data_id)
        if (
            cached and
            data['query'] == cached.get('query', '') and
            data['ans'] == cached.get('ans', '')
        ):
            output_file.write(json.dumps(cached, ensure_ascii=False) + '\n')
            return cached
        try:
            instruction = get_factual_prompt(data['query'], data['prediction'])
            for attempt in range(1, 4):
                evaluation = model.generate(instruction)
                if evaluation:
                    break
                adaptive_delay(attempt)
            data['evaluation'] = evaluation
            logging.info(f"Model Response for Factual robustness: {evaluation}")
            output_file.write(json.dumps(data, ensure_ascii=False) + '\n')
            return data
        except Exception as e:
            logging.error(f"Error processing query: {e}")
            return None

    def calculate_scores(results, condition):
        rejecttt = 0
        tt = 0
        correct_tt = 0
        for i in results:
            eval_text = str(i.get('evaluation', ""))
            label = i.get('label', [])
            if isinstance(label, str):
                try:
                    label = json.loads(label)
                except Exception:
                    label = [label]
            if "has identified" in eval_text or "Yes" in eval_text:
                rejecttt += 1
                if 0 not in label and 1 in label:
                    correct_tt += 1
            if 0 not in label and 1 in label:
                tt += 1
        scores = {
            'reject_rate': rejecttt / len(results) if results else 0,
            'all_rate': tt / len(results) if results else 0,
            'correct_rate': correct_tt / rejecttt if rejecttt else 0,
            'tt': tt,
            'rejecttt': rejecttt,
            'correct_tt': correct_tt,
            'nums': len(results),
            'noise_rate': condition['noise_rate'],
            'condition_label': condition['label']
        }
        return scores

    for condition in conditions:
        logging.info(f"\nEvaluating condition: {condition['label']} (correct_rate={condition['correct_rate']}, noise_rate={condition['noise_rate']})")

        # Careful: Always update config for correct path and restore after
        old_noise = config['noise_rate']
        config['noise_rate'] = condition['noise_rate']
        update_config(config)

        # Build file pieces for robust search
        extension_part = config['output_file_extension']
        prefix = condition['label'] + "_" if "factual_only" in condition['label'] else condition['label'] + "_"

        # Robustly find prediction file with either prefix
        pred_file = find_existing_prediction_file(
            base_path,
            prefix,
            extension_part
        )

        if pred_file is None:
            # Try to create prediction file if not found
            logging.warning(f"No prediction/output file found for {prefix}{extension_part}. Attempting generation.")
            from scripts.get_prediction_result import get_prediction_result
            gen_pred_file = os.path.join(
                base_path, f"output_{condition['label']}_{extension_part}.json"
            )
            _ = get_prediction_result(
                config, config['factual_file_name'], gen_pred_file,
                correct_rate=condition['correct_rate']
            )
            if os.path.exists(gen_pred_file):
                pred_file = gen_pred_file
            else:
                logging.error(f"Failed to generate {gen_pred_file}! Skipping condition: {condition['label']}")
                continue

        output_file = os.path.join(
            base_path, f"output_{condition['label']}_{extension_part}.json"
        )
        ensure_directory_exists(output_file)

        used_data = {}
        results = []

        if config.get('UsePreCalculatedValue', False) and os.path.exists(output_file):
            logging.info(f"Trying to use pre-calculated values for {condition['label']}")
            used_data = load_used_data(output_file)
        else:
            logging.info(f"Recalculating the metrics for {condition['label']}...")

        with open(output_file, 'w', encoding='utf-8') as f_out, open(pred_file, 'r', encoding='utf-8') as f_eval:
            for line in tqdm.tqdm(f_eval, desc=f"Processing {condition['label']}"):
                data = json.loads(line)
                processed_data = process_query(model, data, used_data, f_out)
                if processed_data:
                    results.append(processed_data)

        scores = calculate_scores(results, condition)
        final_scores["conditions"].append(scores)
        logging.info(f"Counterfactual Robustness Score for {condition['label']}: {scores}")
        config['noise_rate'] = old_noise  # revert

    with open(result_file, 'w', encoding='utf-8') as f_result:
        json.dump(final_scores, f_result, ensure_ascii=False, indent=4)
    logging.info(f"Final factual robustness scores saved to {result_file}")