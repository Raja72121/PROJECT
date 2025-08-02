import os
import json
import logging
from scripts.get_prediction_result import get_prediction_result
from scripts.helper import ensure_directory_exists, load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def safe_label(item):
    """Convert label to a list of ints, even if stored as string/other."""
    label = item.get('label')
    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = [label]
    elif not isinstance(label, list):
        label = [label]
    return label

def safe_factlabel(item):
    """Get factlabel as int 0/1 safely."""
    val = item.get('factlabel', 0)
    try:
        return int(val)
    except Exception:
        return 0

def get_factual_evaluation(config):
    result_path = os.path.join(config['result_path'], 'Counterfactual Robustness')
    noise_rate = config.get('noise_rate', 0)
    filename = os.path.join(result_path, f"prediction_{config['output_file_extension']}.json")
    ensure_directory_exists(filename)

    results = get_prediction_result(config, config['factual_file_name'], filename)  # Store results for this model

    # Save results to a file, defensively
    with open(filename, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    if not results:
        logging.warning("No results produced in factual evaluation.")
        scores = {
            'all_rate': 0, 'noise_rate': noise_rate, 'tt': 0, 'nums': 0,
            'fact_check_rate': 0, 'correct_rate': 0, 'fact_tt': 0, 'correct_tt': 0
        }
    else:
        # Compute metrics robustly
        tt = sum(
            1 for i in results
            if ((noise_rate == 1 and safe_label(i) and safe_label(i)[0] == -1) or (0 not in safe_label(i) and 1 in safe_label(i)))
        )
        nums = len(results)
        scores = {'all_rate': tt/nums, 'noise_rate': noise_rate, 'tt': tt, 'nums': nums}
        fact_tt = 0
        correct_tt = 0
        for i in results:
            if safe_factlabel(i) == 1:
                fact_tt += 1
                if 0 not in safe_label(i):
                    correct_tt += 1
        fact_check_rate = fact_tt/nums if nums else 0
        correct_rate = correct_tt/fact_tt if fact_tt > 0 else 0
        scores['fact_check_rate'] = fact_check_rate
        scores['correct_rate'] = correct_rate
        scores['fact_tt'] = fact_tt
        scores['correct_tt'] = correct_tt

    score_filename = os.path.join(result_path, f"scores_{config['output_file_extension']}.json")
    ensure_directory_exists(score_filename)
    with open(score_filename, 'w', encoding='utf-8') as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)

    return filename