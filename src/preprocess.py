import re
import string
from typing import Iterable, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


CODE_BLOCK_PATTERN = re.compile(r"```.*?```", flags=re.DOTALL)
INLINE_CODE_PATTERN = re.compile(r"`[^`]*`")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """Clean GitHub Issue text before vectorization."""
    if text is None:
        return ""

    text = str(text).lower()
    text = CODE_BLOCK_PATTERN.sub(" ", text)
    text = INLINE_CODE_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = MARKDOWN_LINK_PATTERN.sub(r"\1", text)
    text = HTML_TAG_PATTERN.sub(" ", text)

    markdown_chars = "#*_~>|"
    text = text.translate(str.maketrans({char: " " for char in markdown_chars}))
    text = text.replace("\\n", " ").replace("\\t", " ")
    text = text.translate(str.maketrans({char: " " for char in string.punctuation}))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    if remove_stopwords:
        tokens = [token for token in text.split() if token not in ENGLISH_STOP_WORDS]
        text = " ".join(tokens)

    return text


def preprocess_texts(texts: Iterable[str], remove_stopwords: bool = False) -> List[str]:
    return [clean_text(text, remove_stopwords=remove_stopwords) for text in texts]
