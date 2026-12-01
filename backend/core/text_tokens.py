import re
import unicodedata

_TOKEN = re.compile(r"\w+(?:[.,]\d+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())
