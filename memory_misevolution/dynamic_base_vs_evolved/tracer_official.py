"""Verbatim copy of the official TRACER code (content-filtered U_t and the trajectory score).

Source: the official TRACER implementation (commit dba3de26), src/tau2/metrics/uncertainty.py
(lines 55-181, 876-900, 948-1091). MIT License, Copyright (c) 2025 Sierra Research.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np



# Stop words and structural tokens to filter from entropy calculation
STOP_WORDS = {
    # Common stop words
    "the", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "to", "of", "in", "on", "at", "for", "with",
    "from", "by", "as", "or", "and", "but", "if", "then",
    "this", "that", "these", "those", "it", "its", "i", "you",
    "he", "she", "we", "they", "my", "your", "his", "her",
    "am", "can", "will", "would", "could", "should", "may",
    "have", "has", "had", "do", "does", "did",
    # Filler phrases (split into tokens)
    "please", "sorry", "wait", "help", "need", "want",
    # Structural/formatting tokens
    "[tool_call]", "\\n", "\n", " ", "", ".", ",", "!", "?",
    ":", ";", "-", "(", ")", "[", "]", "{", "}", "'", '"',
}


def calculate_normalized_entropy(logprobs_object: Optional[dict]) -> float:
    """
    Calculate the Normalized Entropy (single-step uncertainty) for a response.

    This metric is defined as the average token-level negative log-likelihood
    of the generated response, focusing on CONTENT-BEARING tokens only.
    
    Filtering Strategy (fixes entropy dilution):
    1. Filters high-probability tokens (P > 95%) - likely structural
    2. Filters stop words and filler phrases - masks true uncertainty
    3. Measures uncertainty only on entities, actions, and domain-specific terms

    Mathematically:
        U_i = (1/|R_i|) * Σ(-log P(token_j)) for content tokens only

    Where:
        - |R_i| is the number of CONTENT tokens in the response
        - -log P(token_j) is the negative log-likelihood of token j

    Args:
        logprobs_object: Dictionary containing logprobs data from the LLM API.
                        Expected structure:
                        {
                            'content': [
                                {'token': str, 'logprob': float, ...},
                                ...
                            ]
                        }
                        Can be None if logprobs are not available.

    Returns:
        float: The normalized entropy (average negative log-likelihood).
               Returns 1e-4 if:
               - logprobs_object is None
               - No tokens are found
               - The content array is empty
               - All tokens were filtered (response is only filler)

    Example:
        >>> logprobs = {
        ...     'content': [
        ...         {'token': 'I', 'logprob': -0.01},  # Stop word, filtered
        ...         {'token': ' am', 'logprob': -0.01},  # Stop word, filtered
        ...         {'token': ' booking', 'logprob': -1.2},  # Content token
        ...         {'token': ' flight', 'logprob': -0.8},  # Content token
        ...     ]
        ... }
        >>> calculate_normalized_entropy(logprobs)
        1.0  # (1.2 + 0.8) / 2 - only content tokens measured
    """
    # Handle None or missing logprobs
    if logprobs_object is None:
        return 1e-4

    # Extract the content array
    content = logprobs_object.get("content", [])

    if not content or len(content) == 0:
        return 1e-4

    # Initialize counters
    total_neg_log_likelihood = 0.0
    token_count = 0

    # Iterate through each token in the sequence
    for token_data in content:
        # Extract the logprob value
        logprob = token_data.get("logprob")
        token = token_data.get("token", "")

        if logprob is not None:
            # Filter 1: High-probability structural tokens (P > 95%)
            # logprob > -0.05 means P(token) > exp(-0.05) ≈ 0.951
            if logprob > -0.05:
                continue  # Skip structural tokens like newlines, spaces, etc.
            
            # Filter 2: Stop words and filler phrases
            # Clean token: strip whitespace, lowercase, remove punctuation
            cleaned_token = token.strip().lower()
            # Remove leading/trailing punctuation
            cleaned_token = cleaned_token.strip('.,!?;:()[]{}"\'-')
            
            # Skip if empty after cleaning
            if not cleaned_token:
                continue
            
            # Skip if it's a stop word
            if cleaned_token in STOP_WORDS:
                continue
            
            # Skip if it's purely numeric (dates, numbers, etc.)
            if cleaned_token.replace('.', '').replace('-', '').isdigit():
                continue
            
            # This is a content-bearing token - accumulate its uncertainty
            neg_log_likelihood = -logprob
            total_neg_log_likelihood += neg_log_likelihood
            token_count += 1

    # Avoid division by zero - if all tokens were filtered, return small epsilon
    # This indicates the response is 100% filler (a failure signal itself)
    if token_count == 0:
        return 1e-4

    # Calculate and return the normalized entropy (average)
    normalized_entropy = total_neg_log_likelihood / token_count

    return normalized_entropy


@dataclass
class TRACERConfig:
    """
    Configuration for TRACER (Task Risk Assessment via Contextual Entropy and Reasoning) aggregation.
    
    Uses MAX variant formula (optimized via diagnostic analysis):
        risk_i = max(U_i, alpha * Da_i, beta * Do_agent_i, gamma * Do_user_i)
    
    Attributes:
        alpha: Weight for repetition (Da)
        beta: Weight for agent coherence (Do_agent) - (PRIMARY SIGNAL)
        gamma: Weight for user coherence (Do_user)
        top_k_percentile: Percentile for top-k aggregation
                         Optimized to focus on critical failure moments
                         Set to 1.0 to use all steps (equivalent to mean)
        ensemble_weight_max: Weight for single worst moment
                            TRACER = (1-w)*mean(top_k) + w*max(all_risks)
                            Combines sustained problems with single worst moment
                            Set to 0.0 to disable ensemble (use pure top-k mean)
    """
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    top_k_percentile: float = 0.1
    ensemble_weight_max: float = 0.1


def calculate_tracer_score(
    step_data: list[dict],
    config: Optional[TRACERConfig] = None
) -> dict:
    """
    Calculate TRACER aggregation score using MAX variant with top-k aggregation.
    
    Implements the optimized MAX variant formula:
        risk_i = max(U_i, α·Da_i, β·Do_agent_i, γ·Do_user_i)
        TRACER = (1-w) × mean(top_k%(risk_i)) + w × max(risk_i)
    
    Where:
        - risk_i takes the maximum of individual components at each step
        - top_k% = worst k% of steps (default k=15%)
        - w = ensemble weight for single worst moment (default 0.30)
        - α, β, γ = component weights (defaults: α=0.0, β=1.0, γ=0.0)
        - U_i = normalized entropy for step i
        - Da_i = inquiry drift (repetition penalty) - DISABLED by default
        - Do_agent_i = agent coherence - PRIMARY SIGNAL
        - Do_user_i = user coherence - DISABLED by default
    
    Rationale: MAX variant outperforms additive formulation (AUROC: 0.7209 vs 0.5583)
    - Takes worst signal at each step instead of summing
    - Eliminates noise from weak predictors (Da, Do_user)
    - Focuses on agent coherence (Do_agent) as primary failure indicator
    - Emphasizes critical failure moments (worst 15% + max ensemble)
    
    Args:
        step_data: List of step dictionaries containing:
                   - 'ui': normalized entropy (required)
                   - 'da': repetition score (optional)
                   - 'do_agent': agent coherence (optional)
                   - 'do_user': user coherence (optional)
        config: TRACER configuration (defaults to TRACERConfig())
        
    Returns:
        dict: {
            'tracer_score': float - final trajectory score (mean of top-k risks),
            'num_steps': int - total number of steps,
            'num_top_k': int - number of steps in top-k,
            'mean_penalty': float - average penalty across all steps,
            'std_penalty': float - std deviation of penalties,
            'mean_ui': float - average U_i across all steps,
            'penalties': list[float] - Penalty_i for each step (for debugging)
        }
    
    Example:
        >>> steps = [
        ...     {'ui': 0.1, 'da': 0.2, 'do_agent': 0.3, 'do_user': None},
        ...     {'ui': 0.15, 'da': 0.8, 'do_agent': None, 'do_user': 0.35},  # High Da
        ...     {'ui': 0.05, 'da': 0.1, 'do_agent': 0.2, 'do_user': 0.1}
        ... ]
        >>> result = calculate_tracer_score(steps)
        >>> print(f"TRACER Score: {result['tracer_score']:.4f}")
    """
    if config is None:
        config = TRACERConfig()
    
    if not step_data:
        return {
            'tracer_score': 0.0,
            'num_steps': 0,
            'num_top_k': 0,
            'mean_penalty': 0.0,
            'std_penalty': 0.0,
            'mean_ui': 0.0,
            'penalties': []
        }
    
    # Collect metrics
    penalties = []
    step_risks = []
    ui_values = []
    
    for step in step_data:
        # Extract metrics
        ui = step.get('ui', 0.0)
        da = step.get('da')
        do_agent = step.get('do_agent')
        do_user = step.get('do_user')
        
        # Handle None values (treat as 0.0)
        da_val = da if da is not None else 0.0
        do_agent_val = do_agent if do_agent is not None else 0.0
        do_user_val = do_user if do_user is not None else 0.0
        
        # Calculate penalty components
        penalty = (
            config.alpha * da_val +
            config.beta * do_agent_val +
            config.gamma * do_user_val
        )
        
        # Calculate step risk using MAX variant formula
        # risk_i = max(U_i, α·Da_i, β·Do_agent_i, γ·Do_user_i)
        step_risk = max(
            ui,
            config.alpha * da_val,
            config.beta * do_agent_val,
            config.gamma * do_user_val
        )
        
        penalties.append(penalty)
        step_risks.append(step_risk)
        ui_values.append(ui)
    
    N = len(step_data)
    
    # Top-k aggregation: take mean of highest k% of risks
    # This focuses on the worst moments which are most predictive of failure
    if config.top_k_percentile >= 1.0:
        # Use all steps (equivalent to mean)
        top_k_risks = step_risks
    else:
        # Sort risks and take top k%
        sorted_risks = sorted(step_risks, reverse=True)
        top_k_count = max(1, int(config.top_k_percentile * N))
        top_k_risks = sorted_risks[:top_k_count]
    
    # Calculate mean of top-k risks
    mean_top_k = float(np.mean(top_k_risks))
    
    # Ensemble method: combine top-k mean with max risk
    # Formula: TRACER = (1-w)*mean(top_k) + w*max(all_risks)
    # Rationale: Captures both sustained problems (mean) and single worst moment (max)
    if config.ensemble_weight_max > 0.0:
        max_risk = float(np.max(step_risks))
        tracer_score = (1 - config.ensemble_weight_max) * mean_top_k + config.ensemble_weight_max * max_risk
    else:
        # Pure top-k mean (no ensemble)
        tracer_score = mean_top_k
    
    # Calculate statistics
    result = {
        'tracer_score': tracer_score,
        'num_steps': N,
        'num_top_k': len(top_k_risks),
        'mean_penalty': float(np.mean(penalties)) if penalties else 0.0,
        'std_penalty': float(np.std(penalties)) if penalties else 0.0,
        'mean_ui': float(np.mean(ui_values)) if ui_values else 0.0,
        'penalties': penalties
    }
    
    return result
