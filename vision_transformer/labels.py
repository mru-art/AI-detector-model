"""The ONE rule that decides whether a source folder holds human-drawn or AI-generated art.

    A folder whose name starts with "real"  -> human-drawn art   (real, real_wikiart, real_anime, ...)
    every other folder                      -> AI-generated art  (ai_sdxl, ai_stylebreeder, fake, ...)

Everything else (training labels, metrics, the continual-learning code, ...) calls this function, so the rule lives in
exactly one place. Names written as "<domain>/<folder>" (used by the continual-learning code) are accepted too."""


def is_real_source(name):
    return name.replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("real")
