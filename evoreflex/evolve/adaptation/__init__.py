"""Coverage-aware sampling, action imitation and inherited task memory."""

# Older frozen configurations are content-addressed. Read their field names
# without rewriting the original dictionaries or invalidating their digests.
_LEGACY = {
    "coverage_sampling": "v43_sampling",
    "train_steps": "v43_train_steps",
    "retention": "v43_retention",
    "coverage_study": "v43_study",
}


def setting(config, name, default=None):
    legacy = _LEGACY[name]
    if name in config and legacy in config:
        raise ValueError(f"Duplicate configuration option for {name}")
    return config.get(name, config.get(legacy, default))
