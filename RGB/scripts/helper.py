import json
import os
import time
import logging
from pathlib import Path

# ---------- In-memory Log Buffer ----------
logs = []

# ---------- Robust Helper: Ensure Directory Exists ----------
def ensure_directory_exists(filepath):
    """
    Ensure the parent directory for a given file path exists.
    Accepts a file or directory path; for files, creates the parent folder.
    """
    directory = os.path.dirname(os.path.abspath(filepath))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

# ---------- Adaptive Retry Wait ----------
def adaptive_delay(attempt, max_delay=60):
    """
    Backoff for retry: waits min(5 * attempt, max_delay) seconds.
    """
    delay = min(5 * attempt, max_delay)
    logging.info(f"Retrying after {delay} seconds...")
    time.sleep(delay)

# ---------- Config Loader + Updater ----------
def load_config(config_file="config.json"):
    """
    Load config dict from file and generate 'output_file_extension' for results.
    """
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
        config['output_file_extension'] = (
            f"{config['model_name']}_noise_{config['noise_rate']}_passage_{config['passage_num']}_num_queries_{config['num_queries']}"
        )
        return config
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        return {}

def update_config(config, model_name=None, noise_rate=None, num_queries=None):
    """
    Update config and regenerate 'output_file_extension'.
    """
    if model_name is not None:
        config['model_name'] = model_name
    if noise_rate is not None:
        config['noise_rate'] = float(noise_rate)
    if num_queries is not None:
        config['num_queries'] = int(num_queries)
    config['output_file_extension'] = (
        f"{config['model_name']}_noise_{config['noise_rate']}_passage_{config['passage_num']}_num_queries_{config['num_queries']}"
    )
    return config

# ---------- Dataset Loader ----------
def load_dataset(file_name):
    """
    Load a JSONL dataset (one JSON object per line) from the 'data/' directory.
    """
    dataset = []
    try:
        with open(os.path.join('data', file_name), "r", encoding="utf-8") as f:
            for line in f:
                dataset.append(json.loads(line.strip()))
        logging.info(f"Loaded {len(dataset)} entries from {file_name}")
    except Exception as e:
        logging.error(f"Error loading dataset {file_name}: {e}")
    return dataset

# ---------- Robust Used Data Loader ----------
def load_used_data(filepath):
    """
    Loads processed results into a dict mapping str(id) to data dict.
    """
    used_data = {}
    try:
        if Path(filepath).exists():
            with open(filepath, encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    used_data[str(data['id'])] = data
    except Exception as e:
        logging.error(f"Error loading used data from {filepath}: {e}")
    return used_data

# ---------- Logging for Streamlit UI or Other Real-time Displays ----------
def initialize_logging():
    """
    Sets up custom in-memory logging handler for displaying logs in Streamlit/other UI.
    Only adds the handler once per process.
    """
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # Only add our handler if not already present
    already_installed = False
    for h in logger.handlers:
        if isinstance(h, logging.Handler) and getattr(h, "is_custom_log_handler", False):
            already_installed = True
            break

    if not already_installed:
        class LogHandler(logging.Handler):
            is_custom_log_handler = True
            def emit(self, record):
                log_entry = self.format(record)
                logs.append(log_entry)
                # Optionally: Keep only the last 1000 entries.
                if len(logs) > 1000:
                    del logs[:len(logs) - 1000]
        log_handler = LogHandler()
        log_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        logger.addHandler(log_handler)

def get_logs():
    """
    Return the last ~1000 log messages as a newline-separated string.
    """
    return "\n".join(logs[-1000:])

def update_logs_periodically():
    """
    Generator: yields logs for a UI that polls log content every 2 seconds.
    """
    while True:
        time.sleep(2)
        yield get_logs()