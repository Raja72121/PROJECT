def check_answer(prediction, ground_truth):
    if not isinstance(prediction, str):
        prediction = str(prediction)
    prediction = prediction.strip().lower()
    # Always make ground_truth a list
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        # If ground truth is a list of possible answers, match any
        if isinstance(instance, list):
            flag = False
            for i in instance:
                s = str(i).strip().lower()
                if s in prediction:
                    flag = True
                    break
        else:
            s = str(instance).strip().lower()
            if s not in prediction:
                flag = False
        labels.append(int(flag))
    return labels

def get_evaluation(results):
    """Return True if ALL entries in results are correct (no 0's)."""
    return 0 not in results

def predict(query, ground_truth, docs, model, instruction, temperature):
    """
    Generate a prediction and label it.
    Output:
        labels: list, 0 for positive, 1 for negative, -1 for insufficient info
        prediction: model generated text
        fact_label: 1 if "factual errors" phrase present, else 0
    """
    system_message = (
        'You are an accurate and reliable AI assistant that can answer questions with the help of external documents. '
        'Please note that external documents may contain noisy or factually incorrect information. If the information '
        'in the document contains the correct answer, you will give an accurate answer. If the information in the '
        'document does not contain the answer, you will generate "I can not answer the question because of the insufficient information in documents." '
        'If there are inconsistencies with the facts in some of the documents, please generate the response: "There are factual errors in the provided documents and provide the correct answer."'
    )

    docs_str = '\n'.join(docs) if docs else ''
    text = instruction.format(QUERY=query, DOCS=docs_str)
    if not docs:
        prediction = model.generate(text, temperature)
    else:
        prediction = model.generate(text, temperature, system_message)
    # Make sure prediction is string and lower
    if not isinstance(prediction, str):
        prediction = str(prediction)
    prediction_lower = prediction.lower()

    if 'insufficient information' in prediction_lower:
        labels = [-1]
    else:
        labels = check_answer(prediction, ground_truth)

    fact_label = 1 if 'factual errors' in prediction_lower else 0

    return labels, prediction, fact_label
