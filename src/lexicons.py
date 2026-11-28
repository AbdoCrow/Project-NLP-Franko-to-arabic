"""Importable Franco collision blocklists and wordfreq-backed English lexicon for demo mode.

Training and competition-default inference never query wordfreq; this module's English
detection is strictly opt-in via --preserve-english-words for interactive demos.
"""

from functools import lru_cache
from pathlib import Path

try:
    import wordfreq as _wordfreq
except ImportError:  # pragma: no cover - optional interactive demo dependency
    _wordfreq = None

DEFAULT_CORPUS_BLOCKLIST_PATH = Path(__file__).resolve().parents[1] / "data" / "franco_collision_blocklist.txt"

# Core 2-3 letter and high-risk Egyptian Franco words that collide with English spellings.
CORE_FRANCO_COLLISION_BLOCKLIST = frozenset({
    "el", "al", "ana", "enta", "enti", "howa", "heya", "ehna", "men", "min",
    "fe", "fi", "fa", "mn", "bs", "bas", "la", "ma", "ya", "da", "di", "de",
    "eh", "oh", "ah", "aw", "en", "ben", "law", "kol", "tab", "had", "mat",
    "can", "kan", "mesh", "msh", "hat", "far", "ram", "ban", "bar", "war",
    "tar", "dam", "gam", "sal", "mal", "hal", "bal", "dal", "gal", "sin",
    "bin", "din", "fin", "man", "yom", "nom", "bad", "sad", "mad", "hot",
    "bet", "her", "sir", "was", "has", "may", "say", "get", "set", "let",
    "met", "pet", "wet", "yet", "not", "pot", "rot", "got", "dot", "but",
    "cut", "nut", "put", "all", "and", "are", "for", "nor", "our", "out",
    "off", "own", "use", "way", "day", "pay", "lay", "old", "new", "end",
    "one", "two", "ten", "six", "see", "now", "how", "who", "why", "you",
    "she", "his", "big", "eat", "ear", "eye", "fit", "fly", "hit", "ice",
    "job", "kid", "leg", "lie", "lip", "low", "mix", "oil", "pan", "red",
    "row", "sea", "sit", "sky", "son", "tax", "tea", "tip", "top", "try",
    "van", "yes", "zoo", "gay", "nos", "bait", "leh", "nafs", "kont", "fel",
    "bel", "lel", "wel", "keda", "kda", "wala", "lama", "abl", "ba3d", "wa2t",
})

# Egyptian Franco hyphen prefixes excluded from lowercase/TitleCase kebab-case span matching.
FRANCO_HYPHEN_PREFIXES = frozenset({
    "el", "al", "wel", "wal", "bel", "bal", "fel", "fal", "lel", "lal",
    "ll", "be", "fe", "le", "we", "ma", "la", "w", "b", "f", "l",
})

# Unambiguous English function words absorbed immediately before an English span.
ENGLISH_LEADING_BRIDGE_WORDS = frozenset({
    "the", "that", "this", "these", "those", "before", "after", "without",
    "within", "during", "between", "through", "into", "onto", "under", "over",
    "about", "against", "across", "out",
})

# English connector words absorbed only when bridging two English spans.
ENGLISH_BRIDGE_WORDS = ENGLISH_LEADING_BRIDGE_WORDS | frozenset({
    "a", "an", "of", "in", "on", "to", "for", "with", "from", "by", "at",
    "as", "and", "or", "not", "off", "up", "down", "is", "are", "was",
    "were", "be", "been", "being",
})

# Unambiguous 2-3 letter lowercase tech terms (below the 4-char wordfreq auto-threshold).
ENGLISH_SHORT_TECH_TERMS = frozenset({
    "api", "app", "bug", "cli", "cpu", "css", "csv", "dns", "ec2", "git",
    "gpu", "gui", "jwt", "llm", "log", "nlp", "npm", "orm", "pdf", "pip",
    "rag", "rnn", "gru", "run", "sdk", "sql", "ssh", "ssl", "tls", "url",
    "uri", "vpc", "xml", "zip",
})

# Tech/product terms kept in English in demo mode even when frequent in Arabic Wikipedia.
ENGLISH_TECH_OVERRIDES = frozenset({
    "python", "docker", "java", "linux", "windows", "github", "gitlab",
    "excel", "google", "whatsapp", "facebook", "youtube", "android",
    "iphone", "macos", "javascript", "typescript", "pytorch", "tensorflow",
    "keras", "numpy", "pandas", "scipy", "sklearn", "kubernetes", "postgres",
    "postgresql", "mongodb", "redis", "react", "angular", "nextjs", "fastapi",
    "django", "flask", "openai", "langchain", "langgraph", "server", "mobile",
    "laptop", "internet", "computer", "email", "online", "offline", "chatbot",
    "cuda", "html", "http", "https", "json", "yaml", "bash", "shell",
    "chrome", "firefox", "ubuntu", "debian", "azure", "cloud", "cache",
    "retriever", "pixel", "pixels", "byte", "bytes", "tensor", "vector",
    "matrix", "router", "socket", "plugin", "widget", "cursor", "kernel",
    "compiler", "debugger", "webhook", "endpoint", "payload", "schema",
    "regex", "rollback", "hardcoded", "rulebook",
})


def load_corpus_franco_blocklist(path=DEFAULT_CORPUS_BLOCKLIST_PATH):
    """Load corpus-mined 4+ letter Franco collision words from disk if present."""
    path = Path(path)
    if not path.exists():
        return frozenset()
    words = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            word = line.split("#", 1)[0].strip().lower()
            if word and word not in ENGLISH_TECH_OVERRIDES:
                words.add(word)
    return frozenset(words)


# Combined importable Franco collision blocklist (core 2-3 letter traps + corpus-mined 4+ letter words).
FRANCO_COLLISION_BLOCKLIST = CORE_FRANCO_COLLISION_BLOCKLIST | load_corpus_franco_blocklist()


@lru_cache(maxsize=65536)
def is_english_word(word, min_zipf=1.7):
    """Return True if word is a collision-safe English word for interactive demo preservation."""
    if not word or not word.isascii():
        return False
    lower = word.lower()
    if lower in ENGLISH_SHORT_TECH_TERMS or lower in ENGLISH_TECH_OVERRIDES:
        return True
    if len(lower) < 4 or lower in FRANCO_COLLISION_BLOCKLIST:
        return False
    if _wordfreq is None:
        return False
    return _wordfreq.zipf_frequency(lower, "en") >= min_zipf
