"""Session knowledge-base selections, including the legacy UI sentinel."""

NO_KB_SCOPE = "__none__"


def normalize_kb_scope(names: list[str] | None) -> list[str]:
    if not names:
        return ["all"]
    if NO_KB_SCOPE in names or ":none" in names:
        return [NO_KB_SCOPE]
    return ["all"] if "all" in names else list(dict.fromkeys(names))
