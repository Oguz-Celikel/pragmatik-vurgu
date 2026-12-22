"""BIO aralıklarında başlangıç dahil, bitiş hariçtir. O=0, B=1, I=2."""


def to_spans(tags):
    """Birden çok vurgu bitişik olabilir. Her B yeni bir aralık başlatır."""
    spans = []
    for i, tag in enumerate(tags):
        if tag == 1:
            spans.append([i, i + 1])
        elif tag == 2 and spans and spans[-1][1] == i:
            spans[-1][1] += 1
        elif tag != 0:
            raise ValueError("Geçersiz BIO dizisi.")
    return spans
