"""Single scoring recipe for all frames, independent of dataset and CAD IDs."""


def options(config):
    result = dict(config)
    if result["stack"] == "focus":
        result["stack"] = "focus_peaks"
    if result["stack"] == "cluster":
        result.update(ownership=True, soften=True)
    return result
