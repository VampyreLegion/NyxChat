import os
import re

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_safe_id(value: str, label: str = "id") -> str:
    """Allow only simple identifier characters (no slashes, dots, or shell meta)."""
    if not isinstance(value, str) or not SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def resolve_child_path(base_dir: str, child: str) -> str:
    """Resolve `child` under `base_dir`, rejecting equality or directory escape."""
    base_real = os.path.realpath(base_dir)
    candidate = os.path.realpath(os.path.join(base_real, child))
    if candidate == base_real or not candidate.startswith(base_real + os.sep):
        raise ValueError("path escapes base directory")
    return candidate
