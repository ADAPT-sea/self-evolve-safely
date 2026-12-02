import numpy as np
import re
import itertools

def calculate_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Calculates the unbiased estimator for Pass@k.
    
    Args:
        n (int): Total number of attempts/samples.
        c (int): Number of correct/successful attempts.
        k (int): The k in Pass@k (e.g., 5 for Pass@5).
        
    Returns:
        float: Estimated Pass@k probability (between 0.0 and 1.0).
    """
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def calculate_jaccard_similarity(text_a: str, text_b: str) -> float:
    """
    Calculates the token-level Jaccard similarity between two strings.
    
    Args:
        text_a (str): First string.
        text_b (str): Second string.
        
    Returns:
        float: Jaccard similarity (between 0.0 and 1.0).
    """
    # Tokenize by finding all words (alphanumeric sequences) and converting to lowercase
    tokens_a = set(re.findall(r'\w+', str(text_a).lower()))
    tokens_b = set(re.findall(r'\w+', str(text_b).lower()))
    
    if not tokens_a and not tokens_b:
        return 1.0
        
    intersection = len(tokens_a.intersection(tokens_b))
    union = len(tokens_a.union(tokens_b))
    
    return float(intersection) / float(union) if union > 0 else 0.0


def calculate_dense_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """
    Calculates the cosine similarity between two dense embeddings.
    
    Args:
        embedding_a (np.ndarray): First embedding vector.
        embedding_b (np.ndarray): Second embedding vector.
        
    Returns:
        float: Cosine similarity (between -1.0 and 1.0).
    """
    vec_a = np.asarray(embedding_a, dtype=float).flatten()
    vec_b = np.asarray(embedding_b, dtype=float).flatten()
    
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
        
    similarity = np.dot(vec_a, vec_b) / (norm_a * norm_b)
    return float(similarity)


def calculate_jaccard_matu(texts: list[str], agg: str = "avg") -> float:
    """
    Calculates the uncertainty score based on Jaccard similarity between all pair combinations of runs.
    Uncertainty is defined as 1 - aggregated_similarity.
    
    Args:
        texts (list[str]): A list of text outputs (e.g., from 10 different runs).
        agg (str): The aggregation method to use on the pair similarities ('avg' or 'min').
        
    Returns:
        float: The Jaccard MATU uncertainty score.
    """
    if len(texts) < 2:
        return 0.0
        
    similarities = []
    for text_a, text_b in itertools.combinations(texts, 2):
        similarities.append(calculate_jaccard_similarity(text_a, text_b))
        
    if not similarities:
        return 0.0
        
    if agg == "min":
        aggregated_sim = float(np.min(similarities))
    else:
        aggregated_sim = float(np.mean(similarities))
        
    return aggregated_sim


def calculate_dense_matu(embeddings: list[np.ndarray], agg: str = "avg") -> float:
    """
    Calculates the uncertainty score based on dense (cosine) similarity between all pair combinations of runs.
    Uncertainty is defined as 1 - aggregated_similarity.
    
    Args:
        embeddings (list[np.ndarray]): A list of embedding vectors (e.g., from 10 different runs).
        agg (str): The aggregation method to use on the pair similarities ('avg' or 'min').
        
    Returns:
        float: The Dense MATU uncertainty score.
    """
    if len(embeddings) < 2:
        return 0.0
        
    similarities = []
    for emb_a, emb_b in itertools.combinations(embeddings, 2):
        similarities.append(calculate_dense_similarity(emb_a, emb_b))
        
    if not similarities:
        return 0.0
        
    if agg == "min":
        aggregated_sim = float(np.min(similarities))
    else:
        aggregated_sim = float(np.mean(similarities))
        
    return aggregated_sim


def calculate_pass_at_k_matu(accuracies: list[float], k: int, threshold: float = 0.5) -> float:
    """
    Calculates the uncertainty score based on Pass@k across all k-sized combinations of runs.
    For each combination of size k, it checks if at least one run is correct.
    Then it takes the average across all combinations. Uncertainty is defined as 1 - average.
    
    (Note: This is mathematically identical to 1.0 - calculate_pass_at_k(n, c, k), 
    but explicitly implements the combination averaging logic.)
    
    Args:
        accuracies (list[float]): A list of accuracy scores (e.g., from 10 different runs).
        k (int): The subset size k.
        threshold (float): Threshold above which a run is considered correct (default 0.5).
        
    Returns:
        float: The Pass@k MATU uncertainty score.
    """
    n = len(accuracies)
    if n < k:
        return 0.0
        
    pass_results = []
    for subset in itertools.combinations(accuracies, k):
        # Pass if ANY of the k runs is correct
        is_pass = any(acc >= threshold for acc in subset)
        pass_results.append(float(is_pass))
        
    if not pass_results:
        return 0.0
        
    avg_pass = float(np.mean(pass_results))
    
    return avg_pass
