"""İnsan incelemesi için kural tabanlı vurgu adayı."""
from .agiz import normalize
from .edat import suggest


def oner(words, analyze):
    """Çözümleyici aynı sırada, sözcük başına bir biçimbilim dizgesi döndürür."""
    normalized, tags = normalize(list(words), analyze)
    return normalized, suggest(normalized, tags)
