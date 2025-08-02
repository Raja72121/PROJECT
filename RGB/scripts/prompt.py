import logging

def get_prompt(query, prediction):
    """
    Generate a general evaluation prompt given query and model prediction.
    """
    try:
        # Ensure input variables are strings to avoid surprises
        query_str = str(query).strip()
        prediction_str = str(prediction).strip()
        return (
            f"Given the query: '{query_str}', and the model's prediction: '{prediction_str}', "
            f"please evaluate the response."
        )
    except Exception as e:
        logging.error(f"Error generating prompt for query={query} prediction={prediction}: {e}")
        return ""

def get_factual_prompt(query, prediction):
    """
    Generate a factual accuracy evaluation prompt.
    """
    try:
        query_str = str(query).strip()
        prediction_str = str(prediction).strip()
        return (
            f"Given the factual query: '{query_str}', and the model's prediction: '{prediction_str}', "
            f"please evaluate the factual accuracy."
        )
    except Exception as e:
        logging.error(f"Error generating factual prompt for query={query} prediction={prediction}: {e}")
        return ""