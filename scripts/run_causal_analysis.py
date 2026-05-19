import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import load_config, setup_logging
from src.data_manager import load_pickle, pickle_exists, ensure_directories
from src.llm_client import create_llm_client
from src.causal_analyzer import run_causal_extraction, schedule_delayed_task

import logging

logger = logging.getLogger("traffictext.causal_analysis")


def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(
            description="LLM Causal Extraction"
        )
        parser.add_argument(
            "--config", default="config/settings.yaml",
            help="Path to YAML config file",
        )
        args = parser.parse_args()
        config = load_config(args.config)
        setup_logging()

    ensure_directories(config)

    # Load prerequisites
    if not pickle_exists("corpus", config):
        logger.error("Corpus pickle not found. Run the 'load' stage first.")
        return
    if not pickle_exists("topic_data", config):
        logger.error("Topic data pickle not found. Run the 'topic' stage first.")
        return

    corpus = load_pickle("corpus", config)
    topic_data = load_pickle("topic_data", config)

    client = create_llm_client(config)
    delay = config.get("scheduling", {}).get("delay_hours", 0)

    def _run():
        run_causal_extraction(config, corpus, client, topic_data)

    schedule_delayed_task(_run, delay)
    logger.info("Causal extraction stage complete.")


if __name__ == "__main__":
    main()
