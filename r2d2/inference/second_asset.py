import json

FORMAT = "qwen3_second_drafter_m28_confidence_mixed_v1"


def read_json(path):
    return json.loads(path.read_text())
