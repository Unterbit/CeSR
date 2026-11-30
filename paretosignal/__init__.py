"""CeSR numerical backends, loaded only when requested."""
__all__ = ["SearchEngine", "Settings", "generate"]


def __getattr__(name):
    if name in {"SearchEngine", "Settings"}:
        from .engine import SearchEngine, Settings
        return {"SearchEngine": SearchEngine, "Settings": Settings}[name]
    if name == "generate":
        from .datasets import generate
        return generate
    raise AttributeError(name)
