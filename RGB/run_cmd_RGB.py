import os
import subprocess
import logging

# Use environment variable or default to current directory
TARGET_PATH = os.environ.get("RGB_RAG_BENCH_PATH", os.getcwd())

logging.basicConfig(level=logging.INFO)

try:
    current_path = os.getcwd()
    if current_path != TARGET_PATH:
        os.chdir(TARGET_PATH)
    logging.info(f"Changed working directory to: {os.getcwd()}")
except FileNotFoundError:
    logging.error(f"Error: Directory does not exist: {TARGET_PATH}")
    exit(1)
except PermissionError:
    logging.error(f"Error: Permission denied to access directory: {TARGET_PATH}")
    exit(1)
except Exception as e:
    logging.error(f"Unexpected error: {e}")
    exit(1)
else:
    # Run the streamlit command
    result = subprocess.run(["streamlit", "run", "main.py"])
    logging.info(f"Streamlit finished with return code {result.returncode}")