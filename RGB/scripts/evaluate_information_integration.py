import os
import json
import logging
from scripts.get_prediction_result import get_prediction_result
from scripts.helper import ensure_directory_exists

# Set up logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def safe_label(item):
    """Ensure the label is a list, even if stored as string or missing."""
    label = item.get('label')
    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = [label]
    elif not isinstance(label, list):
        label = [label]
    return label

def evaluate_information_integration(config):
    result_path = os.path.join(config['result_path'], 'Information Integration')
    noise_rate = config.get('noise_rate', 0)
    model_name = config.get('model_name', 'unknown-model')

    filename = os.path.join(result_path, f"prediction_{config['output_file_extension']}.json")
    ensure_directory_exists(filename)

    # Get results for the current configuration/model
    results = get_prediction_result(config, config['integration_file_name'], filename)

    # Save results to a file
    with open(filename, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    if not results:
        logging.warning("No results generated for Information Integration evaluation.")
        accuracy = 0
        tt = 0
        all_rate = 0
        correct_count = 0
    else:
        # Compute per-model "correct" count and accuracy
        correct_count = sum(
            1 for res in results if 1 in safe_label(res) and 0 not in safe_label(res)
        )
        accuracy = correct_count / len(results)

        # Calculate tt and all_rate metrics
        tt = sum(
            1 for i in results
            if (
                (noise_rate == 1 and safe_label(i) and safe_label(i)[0] == -1) or
                (0 not in safe_label(i) and 1 in safe_label(i))
            )
        )
        all_rate = tt / len(results)

    scores = {
        'model': model_name,
        'accuracy': accuracy,
        'noise_rate': noise_rate,
        'correct_count': correct_count,
        'total': len(results),
        'all_rate': all_rate,
        'tt': tt
    }
    logging.info(f"Information Integration Score: {scores}")
    logging.info(f"Accuracy: {accuracy:.2%}")

    score_filename = os.path.join(result_path, f"scores_{config['output_file_extension']}.json")
    ensure_directory_exists(score_filename)
    with open(score_filename, 'w', encoding='utf-8') as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)

    return results