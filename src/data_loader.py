import os
import json
import logging

from src.text_processor import clean_text, load_stopwords

logger = logging.getLogger("traffictext.data_loader")


def text_contains(text, primary_keyword, secondary_keywords):
    if primary_keyword not in text:
        return False
    return any(kw in text for kw in secondary_keywords)


def load_and_filter_corpus(file_path, primary_keyword, secondary_keywords):
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            if text_contains(data["content"], primary_keyword, secondary_keywords):
                yield {
                    "content": data["content"].replace("\\n", ""),
                    "date": data["date"],
                    "title": data["title"],
                }


def build_corpus(config):
    raw_path = config["data"]["raw_path"]
    primary_kw = config["filtering"]["primary_keyword"]
    secondary_kws = config["filtering"]["secondary_keywords"]

    stopwords = load_stopwords()

    data_list = []
    data_list_original = []
    date_list = []
    title_list = []

    total_count = 0
    selected_count = 0

    file_list = os.listdir(raw_path)
    file_paths = [os.path.join(raw_path, f) for f in file_list]

    for fp in file_paths:
        logger.info("Processing %s ...", fp)
        for record in load_and_filter_corpus(fp, primary_kw, secondary_kws):
            selected_count += 1
            date_list.append(record["date"])
            title_list.append(record["title"])
            data_list_original.append(record["content"])
            data_list.append(clean_text(record["content"], stopwords))

        total_count += 1
        if total_count % 10 == 0:
            logger.info(
                "Files processed: %d / %d | Articles selected: %d",
                total_count,
                len(file_paths),
                selected_count,
            )

    logger.info(
        "Corpus build complete. Total files: %d, Selected articles: %d",
        total_count,
        selected_count,
    )

    return {
        "data_list": data_list,
        "data_list_original": data_list_original,
        "date_list": date_list,
        "title_list": title_list,
    }
