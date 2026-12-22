"""Derece zarfı + sıfat yüklemi. Girdi yalnız sözcükler ve biçimbilimdir."""
import re

from .kural import _Tag, _lower

ONE = set("çok oldukça pek gayet biraz epey epeyce hayli fazlasıyla en daha aşırı bayağı".split())
TWO = {("son", "derece"), ("çok", "daha"), ("biraz", "daha"), ("pek", "çok"),
       ("çok", "çok"), ("o", "kadar"), ("bu", "kadar"), ("şu", "kadar")}
END = re.compile(r'[,.:;!?…][”"»’]*$')
STOP = {"Acc","Abl","Dat","Gen","Ins","Loc","P1sg","P2sg","P3sg","P1pl","P2pl","P3pl",
        "Acquire","PastPart","PresPart","Inf1","Inf2","Inf3","FutPart","Caus"}
# Zemberek bazı sıfatları yalın ad veya ikinci tekil kişi iyeliği olarak çözebiliyor.
AMBIGUOUS = re.compile(
    r"(?:üzgün|serin|sıcak|soğuk|temiz|sıkıcı|karanlık|fakir|inatçı|şik[aâ]yetçi|normal|"
    r"semiz|yorgun|şık|yalnız|öfkeli|mutlu|güzel|sevinçli|iyi|kötü|pratik|yanlış|ayıp)"
    r"(?:l[ae]r)?(?:y?(?:[dt][ıiuü]|m[ıiuü]ş|[dt][ıiuü]r)(?:m|n|k|l[ae]r)?|y?[ıiuü]m)?"
)


def adjective(word, tag):
    if tag.count != 1 or word in {"var", "yok", "değil"}:
        return False
    if tag.pos == "Verb" and "Zero" not in tag.morph:
        return False
    if tag.pos not in {"Adjective", "Verb", "Noun"}:
        return False
    if AMBIGUOUS.fullmatch(word) and (tag.root != "Verb" or "Agt" in tag.morph):
        return True
    return ("Adj" in tag.morph and not tag.morph & STOP
            and tag.pos in {"Adjective", "Verb"} and tag.root != "Verb")


def degree_spans(words, tags):
    """Sıfır tabanlı [başlangıç,bitiş). Bir zarfın her kullanımı derece değildir."""
    if len(words) != len(tags):
        raise ValueError("Sözcük ve çözüm sayısı farklı.")
    w = [_lower(s) for s in words]
    result = []
    for j in range(1, len(w)):
        if j >= 2 and tuple(w[j-2:j]) in TWO:
            start = j-2
        elif w[j-1] in ONE:
            start = j-1
        else:
            continue
        if start and w[start-1] in {"ne", "bir", "daha", "en"} and w[start] == "çok":
            continue
        if any(END.search(s) for s in words[start:j]) or any(s.startswith(('“','"','«')) for s in words[start+1:j+1]):
            continue
        head = _Tag.parse(tags[j])
        if not adjective(w[j], head):
            continue
        # “çok güzel bir ev” ve “çok hızlı koştu” yüklem değildir.
        boundary = j+1 == len(w) or END.search(words[j])
        if not boundary and (w[j+1] not in {"ve","ama","fakat","ancak","oysa"} or head.pos != "Verb"):
            continue
        if result and result[-1][1] > start:
            continue
        result.append((start, j+1))
    return result


def _head_only(labels, a, b):
    return (all(y == 0 for y in labels[a:b-1]) and labels[b-1] == 1
            and (b == len(labels) or labels[b] != 2))


def short_spans(labels, spans):
    return [(a, b) for a, b in spans if _head_only(labels, a, b)]


def extend(labels, spans):
    """Başka bir odağı taşımadan yalnız seçilmiş tek sıfatı genişlet."""
    out = list(labels)
    for a, b in short_spans(labels, spans):
        out[a:b] = [1] + [2] * (b-a-1)
    return out


def suggest(words, tags):
    from .devrik import suggest as previous
    row = previous(words, tags)
    labels = extend(row["label_ids"], degree_spans(words, tags))
    return row if labels == row["label_ids"] else dict(row, label_ids=labels, review=True, reason=REASON)


REASON = "Derece zarfı ile sıfat yüklemi tek öbek adayı. Bağlam yalnız dereceyi veya sıfatı öne çıkarıyorsa seçimi daralt."
