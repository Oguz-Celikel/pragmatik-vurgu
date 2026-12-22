"""BIO ile başlangıç dahil, bitiş hariç sözcük aralıkları arasında dönüşüm."""


def to_labels(n, spans):
    """Yan yana iki ayrı öbeği B B olarak koru."""
    tags = [0] * n
    end = 0
    if not isinstance(spans, list):
        raise ValueError("Öbek listesi eksik.")
    for span in spans:
        if (not isinstance(span, list) or len(span) != 2
                or any(type(i) is not int for i in span)
                or not end <= span[0] < span[1] <= n):
            raise ValueError("Öbekler sıralı, cümle içinde ve kesişimsiz olmalı.")
        start, end = span
        tags[start:end] = [1] + [2] * (end-start-1)
    return tags


def to_spans(tags):
    spans = []
    for i, tag in enumerate(tags):
        if tag == 1:
            spans.append([i, i+1])
        elif tag == 2 and spans and spans[-1][1] == i:
            spans[-1][1] += 1
        elif tag != 0:
            raise ValueError("Sözcük etiketleri tutarsız.")
    return spans


def to_bio(spans, length):
    return to_labels(length, [list(span) for span in spans])


def spans_from(labels):
    return [tuple(span) for span in to_spans(labels)]
