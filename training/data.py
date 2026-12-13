"""Read the prepared JSONL splits."""
import json
from pathlib import Path


def read(split):
    return [json.loads(line) for line in Path('data', split+'.jsonl').read_text(encoding='utf8').splitlines()]
