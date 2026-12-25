def decide(probability, threshold):
    """Block at the threshold, send to review from half of it."""
    if probability >= threshold:
        return "block"
    if probability >= threshold / 2:
        return "review"
    return "approve"
