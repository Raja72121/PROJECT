import os
import logging

def ensure_directory_exists(path):
    """
    Ensure the parent directory of the provided path exists.
    If a filename is given, ensures the directory containing it exists.
    If a directory path is given, ensures it exists.
    """
    if os.path.splitext(path)[1]:  # has a file extension, assume it's a filename
        directory = os.path.dirname(os.path.abspath(path))
    else:
        directory = os.path.abspath(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

def get_prediction_file(config, correct_rate):
    """
    Builds and returns the prediction filename for the given config and correct_rate,
    and ensures the parent directory exists.
    """
    try:
        result_path = os.path.join(config['result_path'], 'Counterfactual Robustness')
        filename = os.path.join(
            result_path,
            f"prediction_{config['output_file_extension']}_correct_{correct_rate}.json"
        )
        ensure_directory_exists(filename)  # Always ensure parent dir exists
        return filename
    except Exception as e:
        logging.error(f"Error getting prediction file: {e}")
        return ""