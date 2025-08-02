import logging
from scripts.helper import adaptive_delay, load_dataset, load_used_data
from scripts.process_data import process_data
from scripts.groq_client import GroqClient
from scripts.prediction import predict

# Set up logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_prediction_result(config, data_file_name, prediction_file_name='', correct_rate=0):
    results = []
    dataset = load_dataset(data_file_name)
    modelname = config['model_name']
    num_queries = min(config['num_queries'], len(dataset))
    subdataset = dataset[:num_queries]

    # Only create model if it's a valid model name
    if modelname in config['models']:
        model = GroqClient(modelname)
    else:
        logging.warning(f"Skipping unknown model: {modelname}")
        return []

    # --- Main Caching/Reuse Logic: used_data MUST be a dict of str(id) -> instance ---
    if config.get('UsePreCalculatedValue', False):
        logging.info(f"Trying to use pre-calculated values for report generation")
        used_data = load_used_data(prediction_file_name)  # Should return dict with str keys
    else:
        logging.info(f"Running evaluation for {num_queries} queries...")
        used_data = {}

    for idx, instance in enumerate(subdataset):
        instance_id = str(instance['id'])
        # What is the answer field? Usually 'answer' in originals, 'ans' in cached!
        cached = used_data.get(instance_id)
        # Check for match in cached results
        if (
            cached is not None
            and instance['query'] == cached.get('query', '')
            and instance.get('answer', instance.get('ans', '')) == cached.get('ans', '')
        ):
            results.append(cached)
            continue

        logging.info(f"Executing Query {idx + 1} for Model: {modelname}")
        query, ans, docs = process_data(
            instance, config['noise_rate'], config['passage_num'], data_file_name, correct_rate
        )

        # Retry mechanism for prediction
        for attempt in range(1, config['retry_attempts'] + 1):
            label, prediction, factlabel = predict(
                query, ans, docs, model,
                "Document:\n{DOCS} \n\nQuestion:\n{QUERY}", 0.7
            )
            if prediction:
                break
            adaptive_delay(attempt)

        # Save result for this query
        is_correct = all(x == 1 for x in label)
        logging.info(f"Model Response: {prediction}")
        logging.info(f"Correctness: {is_correct}")

        # Always fill both answer/ans for consistency later
        # (optionally: you may wish to keep both for cross-version compatibility)
        result = {
            'id': instance['id'],
            'query': query,
            'ans': ans,
            'answer': ans,
            'label': label,
            'prediction': prediction,
            'docs': docs,
            'noise_rate': config['noise_rate'],
            'factlabel': factlabel
        }
        results.append(result)

    return results