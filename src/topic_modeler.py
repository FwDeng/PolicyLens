import logging
from gensim.models import KeyedVectors
from bertopic import BERTopic

logger = logging.getLogger("traffictext.topic_modeler")


def _get_hdbscan_model(config):
    min_samples = config["topic_modeling"]["hdbscan_min_samples"]
    try:
        from cuml.cluster import HDBSCAN
        logger.info("Using cuML GPU-accelerated HDBSCAN.")
        return HDBSCAN(
            min_samples=min_samples,
            gen_min_span_tree=True,
            prediction_data=True,
        )
    except ImportError:
        import hdbscan
        logger.warning(
            "cuML not available — falling back to CPU HDBSCAN."
        )
        return hdbscan.HDBSCAN(      # very slow without cuML
            min_samples=min_samples,
            gen_min_span_tree=True,
            prediction_data=True,
        )


def build_topic_model(config):
    w2v_path = config["topic_modeling"]["word2vec_model"]
    language = config["topic_modeling"]["language"]

    logger.info("Loading Word2Vec model from %s ...", w2v_path)
    news_models = KeyedVectors.load_word2vec_format(
        w2v_path, unicode_errors="ignore"
    )

    hdbscan_model = _get_hdbscan_model(config)

    topic_model = BERTopic(
        language=language,
        embedding_model=news_models,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=True,
        verbose=True,
    )
    logger.info("BERTopic model built successfully.")
    return topic_model


def fit_topics(topic_model, data_list):
    logger.info("Fitting topic model on %d documents ...", len(data_list))
    topics, probs = topic_model.fit_transform(data_list)
    topic_info = topic_model.get_topic_info()
    doc_info = topic_model.get_document_info(data_list)
    logger.info("Topic modelling complete. %d topics found.", len(topic_info))
    return topics, probs, topic_info, doc_info


def search_topic(topic_info, topic_text):
    if isinstance(topic_text, list):
        return topic_info[
            topic_info["Name"].apply(
                lambda x: any(t in x for t in topic_text)
            )
        ]
    return topic_info[topic_info["Name"].map(lambda x: topic_text in x)]


def select_topic(doc_info, topic_ids, data_list_original):
    selected = doc_info[doc_info["Topic"].isin(topic_ids)]
    indices = selected.index.tolist()
    originals = [data_list_original[i] for i in indices]
    logger.info(
        "Selected %d documents from %d topics.", len(originals), len(topic_ids)
    )
    return selected, originals
