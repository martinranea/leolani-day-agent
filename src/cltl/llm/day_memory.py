"""Safe file writing for the day agent's JSON files (session state, reconstructed day, readings)."""

import json
import os
import tempfile
from pathlib import Path
from time import sleep


def write_json(path, data):
    """Replace one complete file, so an interrupted write does not truncate it.

    This prototype assumes a single writer per session.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        for attempt in range(3):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 2:
                    raise
                sleep(0.05 * (attempt + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
