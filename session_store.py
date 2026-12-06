import json


def save_session(path, data):
    with open(path, "w", encoding="utf-8") as session_file:
        json.dump(data, session_file, indent=2)


def load_session(path):
    with open(path, "r", encoding="utf-8") as session_file:
        data = json.load(session_file)
    if not isinstance(data, dict):
        raise ValueError("Session file must contain a JSON object.")
    return data
