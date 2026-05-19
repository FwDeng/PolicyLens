import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config, setup_logging
from src.data_manager import save_pickle, load_pickle, pickle_exists, ensure_directories
from src.topic_modeler import build_topic_model, fit_topics, search_topic, select_topic

import logging

logger = logging.getLogger("traffictext.topic_modeling")


def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(
            description="Topic Modelling"
        )
        parser.add_argument(
            "--config", default="config/settings.yaml",
            help="Path to YAML config file",
        )
        args = parser.parse_args()
        config = load_config(args.config)
        setup_logging()

    ensure_directories(config)

    # load corpus
    if not pickle_exists("corpus", config):
        logger.error("Corpus pickle not found. Run the 'load' stage first.")
        return
    corpus = load_pickle("corpus", config)

    # build and fit model
    topic_model = build_topic_model(config)
    topics, probs, topic_info, doc_info = fit_topics(
        topic_model, corpus["data_list"]
    )

    # search for relevant topics
    search_kws = config["topic_modeling"]["search_keywords"]
    matched = search_topic(topic_info, search_kws)
    logger.info("Matched topics:\n%s", matched.to_string())

    topic_ids = matched["Topic"].tolist()
    selected_doc_info, doc_original = select_topic(
        doc_info, topic_ids, corpus["data_list_original"]
    )

    topic_data = {
        "topic_info": topic_info,
        "doc_info": doc_info,
        "all_traffic_topic_info": selected_doc_info,
        "doc_original": doc_original,
        "topic_ids": topic_ids,
    }
    save_pickle(topic_data, "topic_data", config)
    logger.info("Topic modelling stage complete.")


if __name__ == "__main__":
    main()
