"""
Text preprocessing utilities for TrafficText-Pro.

Handles Chinese text tokenization (jieba) and stopword removal (cntext).
"""

import logging
import jieba
import cntext as ct

logger = logging.getLogger("traffictext.text_processor")

# Module-level cache for stopwords
_stopwords = None


def load_stopwords():
    """
    Load the Chinese stopwords set from cntext.

    The result is cached at module level so the dictionary is only
    loaded once per process.

    Returns:
        set: Chinese stopwords.
    """
    global _stopwords
    if _stopwords is None:
        logger.info("Loading Chinese stopwords from cntext ...")
        _stopwords = ct.load_pkl_dict("STOPWORDS.pkl")["STOPWORDS"]["chinese"]
        logger.info("Loaded %d stopwords.", len(_stopwords))
    return _stopwords


def clean_text(text, stopwords=None):
    """
    Tokenize a Chinese text string and remove stopwords.

    Args:
        text: Raw Chinese text.
        stopwords: Optional set of stopwords. If None, the default set
                   is loaded automatically.

    Returns:
        str: Space-separated token string with stopwords removed.
    """
    if stopwords is None:
        stopwords = load_stopwords()
    words = jieba.lcut(text)
    words = [w for w in words if w not in stopwords]
    return " ".join(words)


def causal_variable_process(causal_variables):
    """
    Normalise a causal-variables dictionary returned by the LLM.

    Strips leading/trailing whitespace from all string values
    (including those nested inside lists).

    Args:
        causal_variables: dict with keys like 'treatment', 'outcome',
                          'mediator', 'confounders'.

    Returns:
        dict: Cleaned version of the input.
    """
    cleaned = {}
    for key, value in causal_variables.items():
        if isinstance(value, list):
            cleaned[key] = [v.strip() if isinstance(v, str) else v for v in value]
        elif isinstance(value, str):
            cleaned[key] = value.strip()
        else:
            cleaned[key] = value
    return cleaned
