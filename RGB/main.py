import logging
import sys
import os

try:
    from app import launch_streamlit_app
    from scripts.helper import load_config
    from scripts.download_files import download_file, get_file_list
    from dotenv import load_dotenv
except ImportError as e:
    logging.error(f"Import error: {e}. Please ensure all dependencies are installed.")
    sys.exit(1)

# --- Logging setup (early, so all script logs come out) ---
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s %(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)

load_dotenv()

def main():
    # Load configuration
    config = load_config()
    if not config:
        logging.error("ERROR: Could not load config. Check that config.json exists and is valid.")
        sys.exit(1)

    logging.info(f"Model: {config.get('model_name', 'N/A')}")
    logging.info(f"Noise Rate: {config.get('noise_rate', 'N/A')}")
    logging.info(f"Passage Number: {config.get('passage_num', 'N/A')}")
    logging.info(f"Number of Queries: {config.get('num_queries', 'N/A')}")
    logging.info(f"File extension: {config.get('output_file_extension', 'N/A')}")

    # Download files from the GitHub repository
    files = get_file_list()
    if not files:
        logging.warning("No data files found on the repository or network error. Proceeding may cause application errors.")

    for file in files:
        success = download_file(file)
        if not success:
            logging.warning(f"File '{file}' could not be downloaded.")

    launch_streamlit_app(config)

if __name__ == "__main__":
    main()