import logging
import os
import tempfile

from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file


def is_valid_cache(path, required_keys=()):
    """Validate the header and file extent without reading tensor payloads."""
    try:
        with safe_open(path, framework="pt", device="cpu") as cache:
            keys = set(cache.keys())
            if not keys or not set(required_keys).issubset(keys):
                raise ValueError("empty cache or missing required tensors")
    except FileNotFoundError:
        return False
    except (SafetensorError, OSError, ValueError) as error:
        logging.getLogger(__name__).warning("Rebuilding invalid tensor cache %s: %s", path, error)
        return False
    return True


def atomic_save_file(tensors, filename, metadata=None):
    """Keep the previous cache readable until a complete replacement is ready."""
    filename = os.path.abspath(os.fspath(filename))
    directory = os.path.dirname(filename)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".aitk-cache-", suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        save_file(tensors, temporary, metadata=metadata)
        with open(temporary, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, filename)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
