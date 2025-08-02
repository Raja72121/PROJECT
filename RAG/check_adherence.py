import pickle
import os

def check_adherence_balance(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    # If HuggingFace Dataset, convert to list of dicts
    if hasattr(data, 'to_dict') or hasattr(data, 'features'):
        data = [data[i] for i in range(len(data))]
    positives = sum(1 for q in data if q.get('adherence_score') == 1)
    negatives = sum(1 for q in data if q.get('adherence_score') == 0)
    print(f"{file_path}: Positives (adherence=1): {positives}, Negatives (adherence=0): {negatives}, Total: {len(data)}")

if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), 'storage', 'local_datasets')
    files = [
        os.path.join(base, 'covidqa_test.pkl'),
        os.path.join(base, 'cuad_test.pkl'),
    ]
    for file_path in files:
        check_adherence_balance(file_path) 