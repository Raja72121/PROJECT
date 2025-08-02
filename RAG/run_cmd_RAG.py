import os
import subprocess
import sys

# Define the target directory and app file
target_dir = r"C:\Users\Rajasekar.K\Desktop\AIML\CAPSTONE_FINAL\RAG"
app_file = "app_streamlit.py"

try:
    # Change directory
    os.chdir(target_dir)
    print(f"Changed directory to: {os.getcwd()}")

    # Run Streamlit app
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_file])
except Exception as e:
    print(f"Error: {e}")