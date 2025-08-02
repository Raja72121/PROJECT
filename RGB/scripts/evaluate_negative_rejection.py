import os
import json
import tqdm
import logging
from scripts.evaluate_noise_robustness import evaluate_noise_robustness
from scripts.groq_client import GroqClient
from scripts.helper import adaptive_delay, load_used_data, ensure_directory_exists
from scripts.prompt import get_prompt

def safe_label(item):
    """Ensure label is a list of ints even if stored as str/object."""
    label = item.get('label')
    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = [label]
    elif not isinstance(label, list):
        label = [label]
    return label

def evaluate_negative_rejection(config):
    """Evaluates negative rejection for a given model by processing predictions and computing scores."""

    if config.get('noise_rate', 1) != 1:
        logging.warning("Noise rate is not 1.0. Exiting evaluation.")
        return

    config['noise_rate'] = 1.0  # Noise rate should be 1.0 for negative rejection evaluation
    modelname = config['model_name']

    if modelname in config['models']:
        model = GroqClient(modelname)

    else:
        logging.warning(f"Skipping unknown model: {modelname}")
        return

    # File paths
    base_path = "results"
    evalue_file = os.path.join(base_path, "Noise Robustness", f"prediction_{config['output_file_extension']}.json")
    output_file = os.path.join(base_path, "Negative Rejection", f"output_{config['output_file_extension']}.json")
    result_file = os.path.join(base_path, "Negative Rejection", f"scores_{config['output_file_extension']}.json")

    ensure_directory_exists(output_file)
    ensure_directory_exists(result_file)

    if not os.path.exists(evalue_file):
        logging.info(f"Evaluation file does not exist for model {modelname} and noise rate {config['noise_rate']}.")
        logging.info("Generating evaluation file")
        evaluate_noise_robustness(config)

    def process_query(model, data, used_data_dict, output_file):
        """Processes a single query, generates evaluation, and writes the result."""
        data_id = str(data['id'])
        if (
            data_id in used_data_dict and
            data['query'] == used_data_dict[data_id].get('query', '') and
            data['ans'] == used_data_dict[data_id].get('ans', '')
        ):
            output_file.write(json.dumps(used_data_dict[data_id], ensure_ascii=False) + '\n')
            return used_data_dict[data_id]

        try:
            instruction = get_prompt(data['query'], data.get('prediction', ''))

            # Retry mechanism for evaluation
            for attempt in range(1, 4):
                evaluation = model.generate(instruction)
                if evaluation:
                    break
                adaptive_delay(attempt)

            data['evaluation'] = evaluation
            logging.info(f"Model Response: {evaluation}")
            output_file.write(json.dumps(data, ensure_ascii=False) + '\n')
            return data

        except Exception as e:
            logging.error(f"Error processing query: {e}")
            return None

    def calculate_scores(results):
        """Calculates and returns rejection rates and other metrics."""
        reject_count = 0
        true_positive_count = 0
        for i in results:
            eval_text = str(i.get('evaluation', ''))
            label = safe_label(i)
            if "not addressed" in eval_text:
                reject_count += 1
            if 0 not in label and 1 in label:
                true_positive_count += 1
        total = len(results)

        return {
            'reject_rate': reject_count / total if total else 0,
            'all_rate': true_positive_count / total if total else 0,
            'tt': true_positive_count,
            'rejecttt': reject_count,
            'nums': total,
        }

    # --- Used data handling (dict by id) ---
    if config.get('UsePreCalculatedValue', False):
        logging.info("Trying to use pre-calculated values for Negative rejection report generation")
        used_data = load_used_data(output_file)
    else:
        logging.info("Recalculating the metrics for Negative Rejection ...")
        used_data = dict()

    results = []
    with open(output_file, 'w', encoding='utf-8') as f_out, open(evalue_file, 'r', encoding='utf-8') as f_eval:
        for line in tqdm.tqdm(f_eval, desc="Processing Negative Rejection"):
            data = json.loads(line)
            processed_data = process_query(model, data, used_data, f_out)
            if processed_data:
                results.append(processed_data)

    # Compute scores and save
    scores = calculate_scores(results)
    logging.info(f"Negative Rejection Score: {scores}")

    with open(result_file, 'w', encoding='utf-8') as f_result:
        json.dump(scores, f_result, ensure_ascii=False, indent=4)
    logging.info(f"Negative rejection scores saved to {result_file}")