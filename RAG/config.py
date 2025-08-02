import os

class ConfigConstants:
    DATA_SET_PATH= './storage/'
    DATA_SET_NAMES = [
        'covidqa', 'cuad', 'techqa', 'delucionqa', 'emanual',
        'expertqa', 'finqa', 'hagrid', 'hotpotqa', 'msmarco',
        'pubmedqa', 'tatqa'
    ]

    EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
    RE_RANKER_MODEL_NAME = 'cross-encoder/ms-marco-electra-base'

    GENERATION_MODELS = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "deepseek-r1-distill-llama-70b",
        "deepseek-r1-distill-qwen-32b",
    ]

    VALIDATION_MODELS = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "deepseek-r1-distill-llama-70b",
        "deepseek-r1-distill-qwen-32b",
    ]

    GENERATION_MODEL_NAME = GENERATION_MODELS[0]
    VALIDATION_MODEL_NAME = VALIDATION_MODELS[0]

    DEFAULT_CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

class AppConfig:
    def __init__(self, vector_store, gen_llm, val_llm):
        self.vector_store = vector_store
        self.gen_llm = gen_llm
        self.val_llm = val_llm
        self.loaded_datasets = []  # Start with no datasets loaded

    @staticmethod
    def detect_loaded_datasets():
        print('Calling detect_loaded_datasets')
        """Check which datasets are already stored locally."""
        local_path = ConfigConstants.DATA_SET_PATH + 'local_datasets'
        if not os.path.exists(local_path):
            return []
        dataset_files = os.listdir(local_path)
        loaded_datasets = [
            file.replace("_test.pkl", "") for file in dataset_files if file.endswith("_test.pkl")
        ]
        return loaded_datasets