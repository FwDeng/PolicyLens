import os
import re
import yaml
import logging
import logging.config

_config = None
_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env_vars(value):
    if not isinstance(value, str):
        return value

    def _replacer(match):
        var_name = match.group(1)
        env_val = os.environ.get(var_name, "")
        if not env_val:
            logging.warning(
                "Environment variable '%s' is not set; using empty string.",
                var_name,
            )
        return env_val

    return _ENV_VAR_PATTERN.sub(_replacer, value)


def _walk_and_resolve(obj):
    if isinstance(obj, dict):
        return {k: _walk_and_resolve(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_walk_and_resolve(item) for item in obj]
    else:
        return _resolve_env_vars(obj)


def load_config(path="config/settings.yaml"):
    global _config
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    _config = _walk_and_resolve(raw)
    return _config


def get_config():
    global _config
    if _config is None:
        _config = load_config()
    return _config


def setup_logging(logging_config_path="config/logging.yaml"):
    if os.path.exists(logging_config_path):
        with open(logging_config_path, "r", encoding="utf-8") as f:
            log_cfg = yaml.safe_load(f)
        # Ensure the log file directory exists
        for handler in log_cfg.get("handlers", {}).values():
            filename = handler.get("filename")
            if filename:
                os.makedirs(os.path.dirname(filename), exist_ok=True)
        logging.config.dictConfig(log_cfg)
    else:
        logging.basicConfig(level=logging.INFO)
        logging.warning(
            "Logging config '%s' not found; using basic config.",
            logging_config_path,
        )
