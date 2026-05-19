import os
import json
import pickle
import logging

logger = logging.getLogger("traffictext.data_manager")


def ensure_directories(config):
    dirs = [
        config["data"]["processed_dir"],
        config["data"]["output_dir"],
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        logger.debug("Ensured directory exists: %s", d)


def save_pickle(data, name, config):
    ensure_directories(config)
    path = os.path.join(config["data"]["processed_dir"], f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(data, f)
    logger.info("Saved pickle: %s", path)


def load_pickle(name, config):
    path = os.path.join(config["data"]["processed_dir"], f"{name}.pkl")
    with open(path, "rb") as f:
        data = pickle.load(f)
    logger.info("Loaded pickle: %s", path)
    return data


def pickle_exists(name, config):
    path = os.path.join(config["data"]["processed_dir"], f"{name}.pkl")
    return os.path.isfile(path)


def save_json(data, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("Saved JSON: %s", filepath)


def save_geojson(gdf, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    gdf.to_file(filepath, driver="GeoJSON")
    logger.info("Saved GeoJSON: %s", filepath)
