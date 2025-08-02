import os
import requests
from tqdm import tqdm
import logging

# ========== SETUP LOGGING ==========
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s %(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)

# ========== USER CONSTANTS ==========
LOCAL_SAVE_PATH = "data"  # Path where files will be saved
GITHUB_API_URL = "https://api.github.com/repos/chen700564/RGB/contents/data"
RAW_BASE_URL = "https://raw.githubusercontent.com/chen700564/RGB/master/data/"

# ========== ENSURE DIRECTORY ==========
os.makedirs(LOCAL_SAVE_PATH, exist_ok=True)

def get_file_list():
    """Fetch the list of files from the GitHub repository."""
    try:
        response = requests.get(GITHUB_API_URL, timeout=15)
        response.raise_for_status()
        # Only files of type 'file' and names starting with 'en'
        return [
            file["name"] for file in response.json()
            if file.get("type") == "file" and file["name"].startswith("en")
        ]
    except Exception as e:
        logging.error(f"Error fetching file list: {e}")
        return []

def file_exists_in_local_directory(file_name):
    """Check if a file with the given name exists in the local directory."""
    local_file_path = os.path.join(LOCAL_SAVE_PATH, file_name)
    return os.path.exists(local_file_path)

def download_file(file_name):
    """Download a file if it doesn't exist locally."""
    local_file_path = os.path.join(LOCAL_SAVE_PATH, file_name)
    if file_exists_in_local_directory(file_name):
        logging.info(f"File already exists: {file_name}. Skipping download.")
        return True
    file_url = RAW_BASE_URL + file_name
    try:
        with requests.get(file_url, stream=True, timeout=30) as response:
            if response.status_code == 200:
                total_size = int(response.headers.get("content-length", 0))
                # Use temp file to prevent partially-written files on failure
                tmp_file_path = local_file_path + ".tmp"
                with open(tmp_file_path, "wb") as file, tqdm(
                    total=total_size, unit="B", unit_scale=True, desc=file_name, leave=False
                ) as progress:
                    for chunk in response.iter_content(chunk_size=1024):
                        if chunk:
                            file.write(chunk)
                            progress.update(len(chunk))
                # Move temp file to final destination
                os.replace(tmp_file_path, local_file_path)
                logging.info(f"Downloaded: {file_name}")
                return True
            else:
                logging.error(f"Failed to download {file_name}: {response.status_code}")
                return False
    except Exception as e:
        logging.error(f"Error downloading {file_name}: {e}")
        return False

if __name__ == "__main__":
    # Example: Download all 'en*' files not present locally
    files = get_file_list()
    if not files:
        logging.warning("No files to download.")
    else:
        for fname in files:
            download_file(fname)