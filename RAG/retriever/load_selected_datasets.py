import logging
from data.load_dataset import load_data
from retriever.embed_documents import embed_documents
from retriever.chunk_documents import chunk_documents

loaded_datasets = set()  # Keep track of loaded datasets

def load_selected_datasets(selected_datasets, config) -> str:
    """Load, chunk, and embed selected datasets."""
    global loaded_datasets

    if not selected_datasets:
        return "No dataset selected."

    # Reset loaded_datasets and config.loaded_datasets to only the current selection
    loaded_datasets.clear()
    loaded_datasets.update(selected_datasets)
    config.loaded_datasets = list(selected_datasets)

    all_chunked_documents = []
    datasets = {}

    for data_set_name in selected_datasets:
        logging.info(f"Loading dataset: {data_set_name}")
        ds = load_data(data_set_name)
        # Convert to list of dicts if needed
        if hasattr(ds, 'to_dict') or hasattr(ds, 'features'):
            ds_list = [ds[i] for i in range(len(ds))]
        elif isinstance(ds, list):
            ds_list = ds
        else:
            try:
                ds_list = list(ds)
            except Exception:
                ds_list = []
        # Add dataset_name to each question dict
        for q in ds_list:
            if isinstance(q, dict):
                q['dataset_name'] = data_set_name
        datasets[data_set_name] = ds_list

        # Set chunk size
        chunk_size = 4000 if data_set_name == 'cuad' else 1000  # Example chunk sizes
        
        # Chunk documents
        chunked_documents = chunk_documents(datasets[data_set_name], chunk_size=chunk_size, chunk_overlap=200)
        all_chunked_documents.extend(chunked_documents)
        # Logging final count
        logging.info(f"Total chunked documents: {len(all_chunked_documents)}")

        # Mark dataset as loaded
        loaded_datasets.add(data_set_name)

    # Embed documents
    config.vector_store = embed_documents(all_chunked_documents)
    logging.info("Documents embeding completed.")
    
    # Store the loaded dataset(s) in config for batch evaluation
    merged = []
    for ds_list in datasets.values():
        merged.extend(ds_list)
    config.loaded_dataset_obj = merged

    return loaded_datasets #f"Loaded datasets: {', '.join(loaded_datasets)}"