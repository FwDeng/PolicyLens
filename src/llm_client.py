import logging
import requests

logger = logging.getLogger("traffictext.llm_client")


class BaseLLMClient:
    def __init__(self, llm_cfg):
        self.api_key = llm_cfg.get("api_key", "")
        self.base_url = llm_cfg.get("base_url", "")
        self.default_model = llm_cfg.get("model", "")
        self.default_max_tokens = llm_cfg.get("max_tokens", 8000)
        self.default_temperature = llm_cfg.get("temperature", 0.7)
        self.timeout = llm_cfg.get("timeout", 30)
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        if not self.api_key:
            logger.warning(
                "%s API key is empty. Set the corresponding environment "
                "variable or update config/settings.yaml.",
                self.__class__.__name__,
            )

    def _build_payload(self, prompt, model, max_tokens, temperature):
        return {
            "model": model or self.default_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens or self.default_max_tokens,
            "temperature": (
                temperature if temperature is not None
                else self.default_temperature
            ),
            "stream": False,
        }

    def call_api(self, prompt, model=None, max_tokens=None, temperature=None):
        payload = self._build_payload(prompt, model, max_tokens, temperature)

        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as exc:
            logger.error(
                "%s API request failed: %s", self.__class__.__name__, exc
            )
            return None


class DeepSeekAPI(BaseLLMClient):
    def __init__(self, config):
        super().__init__(config["llm"]["deepseek"])
        logger.info(
            "DeepSeek client initialised (model=%s).", self.default_model
        )


class QwenAPI(BaseLLMClient):
    def __init__(self, config):
        super().__init__(config["llm"]["qwen"])
        logger.info(
            "Qwen client initialised (model=%s).", self.default_model
        )


class ChatGPTAPI(BaseLLMClient):
    def __init__(self, config):
        super().__init__(config["llm"]["chatgpt"])
        logger.info(
            "ChatGPT client initialised (model=%s).", self.default_model
        )


_PROVIDERS = {
    "deepseek": DeepSeekAPI,
    "qwen": QwenAPI,
    "chatgpt": ChatGPTAPI,
}


def create_llm_client(config):
    provider = config["llm"].get("provider", "deepseek").lower()
    cls = _PROVIDERS.get(provider)
    if cls is None:
        supported = ", ".join(_PROVIDERS.keys())
        raise ValueError(
            f"Unknown LLM provider '{provider}'. "
            f"Supported providers: {supported}"
        )
    return cls(config)
