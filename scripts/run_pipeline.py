import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config, setup_logging
from src.data_manager import save_pickle, load_pickle, pickle_exists, ensure_directories
from src.data_loader import build_corpus
from src.topic_modeler import build_topic_model, fit_topics, search_topic, select_topic
from src.llm_client import create_llm_client
from src.causal_analyzer import run_causal_extraction, schedule_delayed_task

import logging

logger = logging.getLogger("traffictext.pipeline")

STAGES = ["all", "load", "topic", "llm", "stats"]


def stage_load(config):
    if pickle_exists("corpus", config):
        logger.info("Corpus pickle found — loading from cache.")
        return load_pickle("corpus", config)
    logger.info("Building corpus from raw data ...")
    corpus = build_corpus(config)
    save_pickle(corpus, "corpus", config)
    return corpus


def stage_topic(config, corpus):
    if pickle_exists("topic_data", config):
        logger.info("Topic data pickle found — loading from cache.")
        return load_pickle("topic_data", config)

    topic_model = build_topic_model(config)
    topics, probs, topic_info, doc_info = fit_topics(
        topic_model, corpus["data_list"]
    )

    # search and select transportation-related topics
    search_kws = config["topic_modeling"]["search_keywords"]
    matched_topics = search_topic(topic_info, search_kws)
    topic_ids = matched_topics["Topic"].tolist()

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
    return topic_data


def stage_llm(config, corpus, topic_data):
    client = create_llm_client(config)
    delay = config.get("scheduling", {}).get("delay_hours", 0)

    def _run():
        run_causal_extraction(config, corpus, client, topic_data)

    schedule_delayed_task(_run, delay)


def stage_stats(config):
    from scripts.run_statistics import main as stats_main
    stats_main(config)


def main():
    parser = argparse.ArgumentParser(
        description="Full Pipeline"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to YAML config file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=STAGES,
        help="Pipeline stage to run (default: all)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging()
    ensure_directories(config)

    logger.info("=== Pipeline ===")
    logger.info("Stage: %s", args.stage)

    if args.stage in ("all", "load"):
        corpus = stage_load(config)
    else:
        corpus = load_pickle("corpus", config) if pickle_exists("corpus", config) else None

    if args.stage in ("all", "topic"):
        if corpus is None:
            logger.error("Corpus not available. Run the 'load' stage first.")
            return
        topic_data = stage_topic(config, corpus)
    else:
        topic_data = load_pickle("topic_data", config) if pickle_exists("topic_data", config) else None

    if args.stage in ("all", "llm"):
        if corpus is None or topic_data is None:
            logger.error("Corpus or topic data not available. Run previous stages first.")
            return
        stage_llm(config, corpus, topic_data)

    if args.stage in ("all", "stats"):
        stage_stats(config)

    logger.info("=== Pipeline finished ===")


if __name__ == "__main__":
    main()
