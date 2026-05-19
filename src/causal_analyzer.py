import os
import ast
import sched
import time
import logging
import traceback
from datetime import datetime

from src.data_manager import save_json

logger = logging.getLogger("traffictext.causal_analyzer")

# Prompt template
_PROMPT_TEMPLATE = """Please perform the following tasks based on a news document:
  1. Extract causal variables;
  2. Construct an integrated causal graph in DOT format;
  3. Summarize a keyword.
  
  Detailed requirements:
  Causal variables should be returned as an object in the following format:
  {
      "treatment": (specific content),
      "outcome": (specific content),
      "mediator": (specific content),
      "confounders": (specific content, can be a list)
  }
  
  The following is a specific example of the output:
  {
      "causal_variables": {
          "treatment": "Congestion pricing",
          "outcome": "Central zone vehicle flow",
          "mediator": "Metro passenger volume",
          "confounders": ["Transit alternative capacity", "Income level"]
      },
      "cause_effect_diagram": digraph {
          "Congestion pricing" -> "Central zone vehicle flow";
          "Congestion pricing" -> "Metro passenger volume";
          "Metro passenger volume" -> "Central zone vehicle flow";
          "Transit alternative capacity" -> "Metro passenger volume";
          "Income level" -> "Congestion pricing";
          "Income level" -> "Central zone vehicle flow";
      },
      "key_word": "Congestion pricing"
  }
  
  The following is the news document to be processed:
{text}
"""


def build_prompt(text):
    return _PROMPT_TEMPLATE.format(text=text)


def _parse_llm_response(content):
    if not content or content.strip() in ("", "{}"):
        return None
    try:
        return ast.literal_eval(content)
    except (ValueError, SyntaxError) as exc:
        logger.warning("Failed to parse LLM response: %s", exc)
        logger.debug("Raw content: %s", content)
        return None


def process_single_document(
    text,
    client,
    doc_id,
    text_id,
    success_id,
    data_list_original,
    title_list,
    date_list,
    all_traffic_topic_info,
    config,
):
    prompt = build_prompt(text)
    response = client.call_api(prompt)

    if response is None:
        logger.warning("API returned no result for document %d.", text_id)
        return False

    content = (
        response.get("choices", [{}])[0].get("message", {}).get("content")
    )
    extracted_data = _parse_llm_response(content)

    if extracted_data is None:
        logger.info("Document %d: topic not relevant (empty response).", text_id)
        return False

    try:
        causal_variables = extracted_data["causal_variables"]
        causal_variables_en = extracted_data["causal_variables_en"]
        cause_effect_diagram = extracted_data["cause_effect_diagram"]

        cause_effect_diagram = cause_effect_diagram.replace("\n", "")
        cause_effect_diagram = cause_effect_diagram.replace(
            "digraph {", "digraph {{"
        )
        cause_effect_diagram += "}"
        cause_effect_diagram = eval(f'f"{cause_effect_diagram}"')

        key_word = extracted_data["key_word"]
        key_word_en = extracted_data["key_word_en"]
        location = extracted_data["location"]

        result = {
            "Document": data_list_original[doc_id],
            "Title": title_list[doc_id],
            "Date": date_list[doc_id],
            "Top_10_words": all_traffic_topic_info.loc[doc_id]["Top_n_words"],
            "Causal_variables": causal_variables,
            "Causal_variables_en": causal_variables_en,
            "Causal_diagram": cause_effect_diagram,
            "Key_word": key_word,
            "Key_word_en": key_word_en,
            "Location": location,
        }

        output_path = os.path.join(
            config["data"]["output_dir"],
            f"corpus_{success_id:06d}.json",
        )
        save_json(result, output_path)
        logger.info("Document %d processed successfully.", text_id)
        return True

    except Exception:
        logger.error("Error processing document %d:", text_id)
        traceback.print_exc()
        logger.debug("Raw content: %s", content)
        return False


def run_causal_extraction(config, corpus, client, topic_data):
    all_traffic_topic_info = topic_data["all_traffic_topic_info"]
    doc_original = topic_data["doc_original"]
    indices = all_traffic_topic_info.index.tolist()

    extracted_data_list = []
    success_id = 1

    for text_id, doc_id in enumerate(indices):
        ok = process_single_document(
            text=doc_original[text_id],
            client=client,
            doc_id=doc_id,
            text_id=text_id,
            success_id=success_id,
            data_list_original=corpus["data_list_original"],
            title_list=corpus["title_list"],
            date_list=corpus["date_list"],
            all_traffic_topic_info=all_traffic_topic_info,
            config=config,
        )
        if ok:
            success_id += 1

    logger.info(
        "Causal extraction complete. %d / %d documents succeeded.",
        success_id - 1,
        len(indices),
    )
    return extracted_data_list


def schedule_delayed_task(task_fn, delay_hours):
    if delay_hours <= 0:
        logger.info("Executing task immediately.")
        task_fn()
        return

    delay_seconds = delay_hours * 3600
    scheduler = sched.scheduler(time.time, time.sleep)
    logger.info(
        "Current time: %s — task will execute in %.1f hour(s).",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        delay_hours,
    )
    scheduler.enter(delay_seconds, 1, task_fn)
    scheduler.run()
