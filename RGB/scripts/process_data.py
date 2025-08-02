import logging
import random
import math


def process_data(instance, noise_rate, passage_num, filename, correct_rate=0):
    """Process the data for generating a noisy, factual, or integrated document set."""
    try:
        query = instance['query']
        ans = instance['answer']
    except KeyError as e:
        logging.error(f"Missing key in instance: {e}")
        return None, None, []

    logging.info(f"Processing Query: {query}")

    docs = []
    # Make safe shallow copies
    positive = list(instance.get('positive', []))
    negative = list(instance.get('negative', []))
    positive_wrong = list(instance.get('positive_wrong', []))

    # ==== "_int" (information integration) case ====
    if '_int' in filename:
        # Best effort: select up to one from each positive slot (which is a list of candidates), shuffled
        for doc_list in positive:
            picks = list(doc_list)  # don't mutate underlying data
            random.shuffle(picks)
            if picks:
                docs.append(picks[0])
        # Fill remaining required pos_num
        pos_num = passage_num - math.ceil(passage_num * noise_rate)
        while len(docs) < pos_num:
            for doc_list in positive:
                if len(doc_list) > (len(docs) % len(doc_list)):
                    docs.append(doc_list[len(docs) % len(doc_list)])
                    if len(docs) == pos_num:
                        break
            if not positive:
                break  # Prevent infinite loop if empty
        # Fill remaining with negatives
        neg_num = passage_num - len(docs)
        if neg_num > 0:
            docs += negative[:neg_num]

    # ==== "_fact" (factual/counterfactual robustness) case ====
    elif '_fact' in filename:
        correct_num = math.ceil(passage_num * correct_rate)
        neg_num = math.ceil(passage_num * noise_rate)
        # For factual only, use just positive + negative
        if correct_rate == 1.0:
            correct_num = min(correct_num, passage_num - neg_num)
            pos_wrong_num = 0
        else:
            pos_wrong_num = passage_num - neg_num - correct_num
            if pos_wrong_num < 0:
                pos_wrong_num = 0

        chosen_positive = random.sample(positive, min(correct_num, len(positive)))
        docs.extend(chosen_positive)
        # Negatives for noise
        if neg_num > 0:
            docs += negative[:min(neg_num, len(negative))]
        # Counterfactual docs
        if pos_wrong_num > 0 and correct_rate < 1.0 and positive_wrong:
            chosen_pos_wrong = random.sample(positive_wrong, min(len(positive_wrong), pos_wrong_num))
            docs += chosen_pos_wrong
        # Fill any missing with more negatives (only if still under limit)
        if len(docs) < passage_num:
            n_fill = passage_num - len(docs)
            docs += [doc for doc in negative if doc not in docs][:n_fill]
        # Final shuffle and cap
        random.shuffle(docs)
        docs = docs[:passage_num]

    # ==== Default case ====
    else:
        neg_num = math.ceil(passage_num * noise_rate)
        pos_num = passage_num - neg_num
        pos_sub = positive[:min(pos_num, len(positive))]
        neg_sub = negative[:min(neg_num, len(negative))]
        docs = pos_sub + neg_sub
        logging.info(f"Using {len(pos_sub)} positive and {len(neg_sub)} negative docs as context")
        random.shuffle(docs)

    return query, ans, docs