"""İlk öneriyi devrik cümle ve konuşma sınırları açısından değerlendir."""
import re

from .kural import _Tag, _lower, _WH
from .aralik import to_labels, to_spans


_REPORT = set("dedi demiş der diyor dediler demişler dediğinde demişti diye sordu sormuş seslendi seslenmiş bağırdı bağırmış söyledi söylemiş".split())
_PARTICLES = {"mi", "mı", "mu", "mü", "de", "da", "ki", "bile", "dahi", "değil", "yalnızca", "sadece"}
_BOUNDARY = re.compile(r'[,;:!?…\.][”»"’]*$')
_OPEN = ('“', '"', '«', '–', '—', '-')
_REPEAT = re.compile(r'(.+?)(?:y?[ae]bildiğin(?:iz)?)$')
_TITLE = {"çoban", "usta", "avcı", "kaptan", "kral", "prens", "prenses", "kraliçe", "dede"}
_PAIR = {("yüzü", "gözü"), ("eli", "ayağı"), ("eşi", "dostu"), ("anası", "babası")}


def _same_imperative(verb, participle, tag):
    """'At' ad da olabilir. Yeterlik + sıfat-fiil, ortak gövde ve ikinci kişi ara."""
    match = _REPEAT.fullmatch(participle)
    if not match or tag.root != "Verb" or not {"Able", "PastPart"} <= tag.morph:
        return False
    stem = match[1]
    return stem == verb or (verb, stem) in {("git", "gid"), ("et", "ed"), ("ye", "yi"), ("de", "di")}


def _start(words, i):
    return (i == 0 or words[i].startswith(_OPEN) or
            (_BOUNDARY.search(words[i-1]) and
             (words[i-1].endswith((':', '!', '?', ';')) or words[i][:1].isupper())))


def _finite(t):
    return t.pos == t.root == "Verb" and t.count == 1 and "Zero" not in t.morph


def _speech(words, w, t, raw, lo, end):
    """Açık söz başı ile aktarma fiili arasındaki tek yargı. [lo, end)"""
    hi = next((i for i in range(lo+1, end) if w[i] in _REPORT), end)
    if hi-lo < 2 or any(not w[i] or t[i].count != 1 for i in range(lo, hi)):
        return
    if any(_BOUNDARY.search(words[k]) or words[k].endswith(('”', '»', '"'))
           or words[k+1].startswith(_OPEN) for k in range(lo, hi-1)):
        return
    if any("?" in words[j] or w[j] in _PARTICLES | _WH or
           t[j].pos in {"Question", "Conjunction"} or t[j].morph & {"Cond", "Desr"}
           for j in range(lo, hi)):
        return
    finite = [j for j in range(lo, hi) if _finite(t[j])]
    # Ad / emir eşsesliliği. Açık nesne kalıbı dışında 'at' sözcüğü tek başına yetmez.
    if (not finite and w[lo] in {"al", "at"} and hi-lo == 3
            and w[lo+1] in {"bu", "şu", "elindeki", "elinizdeki"}
            and t[hi-1].pos == "Noun" and t[hi-1].morph & {"Acc", "P3sg"}
            and w[hi-1].endswith(("ı", "i", "u", "ü"))):
        return lo, hi, lo, lo, lo+1, "Baştaki sözcük emir olabilir. Ardından belirli bir nesne geliyor. Ad okumasını da denetle."
    if len(finite) != 1:
        return
    k = finite[0]
    if k == hi-1 or w[k] in _REPORT or w[k] == "sakın":
        return
    if (w[k] in {"bak", "bakın"} and w[lo:k] not in (["bana"], ["şuna"], ["ona"])) or w[lo:lo+2] == ["oh", "olsun"]:
        return
    if any(x in {"var", "yok", "gerek", "lazım"} for x in w[k+1:hi]):
        return
    if "Opt" in t[k].morph and k > lo:
        return
    if hi-k > 3 and "Imp" not in t[k].morph:
        return
    if "Imp" not in t[k].morph and not words[lo].startswith(_OPEN):
        return
    if hi < end and words[hi].endswith(":"):
        return
    if w[lo] in {"tabi", "tabii", "tamam", "peki"} or (w[lo:k] == ["hadi"] and "Imp" not in t[k].morph):
        return
    # Yanlış emir çözümleri (Uçurtma, Okun, Koyun) ve sıfat-fiil ihtimali.
    if ("Imp" in t[k].morph and (w[k] in {"okun", "koyun", "uçurtma"} or w[k].endswith(("ma", "me"))) and
            not (words[lo].startswith(_OPEN) or hi < end or words[hi-1].endswith("!"))):
        return
    if any(t[i].pos == "Verb" for i in range(lo, hi) if i != k):
        return
    if w[lo:lo+2] in (["gel", "zaman"], ["git", "zaman"]):
        return
    if k == lo+1 and w[lo] == "hoş" and w[k].startswith("gel"):
        return lo, hi, k, lo, k+1, "Aktarılan sözün başında karşılama ifadesi bir bütün. Sondaki hitabı ayrıca kontrol et."
    if k == lo or w[lo:k] == ["hadi"]:
        reason = "Sözün başındaki yüklem aday. Sonraki hitabı veya tümleci bağlamla birlikte kontrol et."
        return lo, hi, k, k, k+1, reason
    if hi == end:
        return
    # Öbek sınırlarını önceki kurallarla, bu kez yalnız alıntı içinde çöz.
    from .sozgrubu import suggest as base
    inner = base(words[lo:hi], raw[lo:hi])
    spans = to_spans(inner["label_ids"])
    if len(spans) == 1 and spans[0][1] == k-lo:
        return lo, hi, k, lo+spans[0][0], k, "Aktarma fiilini ayırınca devrik sözde yüklemden önceki öge öne çıkıyor."


def _candidates(words, w, t, raw):
    n = len(w)
    for i in range(n):
        if not _start(words, i):
            continue
        if (i+2 < n and w[i+2] == "kadar" and (i+3 == n or w[i+3] in _REPORT)
                and not any(_BOUNDARY.search(word) for word in words[i:i+2])
                and not any("?" in word for word in words[i:i+3])
                and _same_imperative(w[i], w[i+1], t[i+1])):
            yield (i, i+3, i, i, i+1, "Tekrarlanan eylemde baştaki emir seçildi. Sonraki iki sözcük miktarı bildiriyor.")
            continue
        item = _speech(words, w, t, raw, i, n)
        if item:
            yield item


def refine(words, tags, prior):
    """Yalnız açık bir devrik yapı bulunduğunda, öteki yargıların öbeklerini koru."""
    if not words or len(words) != len(tags) or len(words) != len(prior["label_ids"]):
        raise ValueError("Sözcük, çözüm ve etiket sayısı farklı.")
    t = [_Tag.parse(tag) for tag in tags]
    w = [_lower(word) for word in words]
    before = list(map(tuple, to_spans(prior["label_ids"])))
    spans = list(before)
    reasons = []
    pred = prior.get("predicate")
    for lo, hi, k, a, b, reason in _candidates(words, w, t, tags):
        hits = [(x,y) for x,y in spans if x < hi and y > lo]
        if len(hits) > 1 or any(not lo <= x < y <= hi for x,y in hits):
            continue
        if not hits:
            if not lo or any(x >= hi for x, y in spans):
                continue
            # "Kurbağalardan biri, Gel kardeşim!" gibi tek sözlü aktarımlarda
            # önceki konuşmacı seçimini değiştir. Bağımsız yargıları ise sakla.
            if not any(_finite(q) for q in t[:lo]):
                if len(spans) != 1 or spans[0][1] != lo:
                    continue
                hits = list(spans)
            elif not words[lo-1].endswith(":") or "Imp" not in t[k].morph:
                continue
        if hits == [(a, b)]:
            continue
        spans = sorted([s for s in spans if s not in hits] + [(a,b)])
        reasons.append(reason)
        pred = k
    # Paralel iki kısa yargı. -mış bazen ad + ek fiil diye çözülür.
    if (len(w) == 4 and words[1].endswith((",", ";")) and "?" not in "".join(words)
            and all(t[k].pos == "Verb" and t[k].count == 1 and t[k].morph & {"Narr", "Past"}
                    and t[k+1].pos in {"Noun", "Pronoun"} and w[k+1] not in _WH
                    and not _BOUNDARY.search(words[k]) for k in (0, 2))
            and (_finite(t[0]) or _finite(t[2]))):
        spans = [(0, 1), (2, 3)]
        pred = 2
        reasons.append("İki paralel devrik yargı var. İkisinde de baştaki yüklem ayrı odak adayı.")
    if prior["rule"] == "inverted" and spans == before and len(spans) == 1:
        a, b = spans[0]
        if a and b == pred and b < len(w)-1 and not _BOUNDARY.search(words[a-1]):
            left = a
            if (w[a-1] in _TITLE and words[a][:1].isupper() and words[a-1][:1].isupper()
                    or tuple(w[a-1:a+1]) in _PAIR
                    or w[a-1] in {"nefis", "garip", "leziz", "kocaman", "güzel", "küçük"} and t[b-1].pos == "Noun"):
                left -= 1
            elif (a >= 2 and w[a-2:a] in (["bir","parça"], ["bir","avuç"], ["bir","dilim"]) and
                  t[a].pos == "Noun" and not _BOUNDARY.search(words[a-2])):
                left -= 2
            elif "Rel" in t[a-1].morph and w[a] == "en" and t[b-1].pos == "Noun":
                left -= 1
            elif w[a] == "bir" and w[a+1:a+2] == ["tane"] and t[a-1].pos == "Numeral":
                while left and t[left-1].pos == "Numeral" and not _BOUNDARY.search(words[left-1]):
                    left -= 1
                if left and w[left-1] == "tam" and not _BOUNDARY.search(words[left-1]):
                    left -= 1
            if left < a:
                spans = [(left,b)]
                reasons.append("Devrik cümlede yüklemin önündeki ögeyi tamamlayan sözcükler birlikte seçildi.")
    if spans == before:
        return prior
    return dict(prior, label_ids=to_labels(len(words), [list(p) for p in spans]), predicate=pred,
                rule="clause" if len(spans)>1 else "initial" if spans[0][0]<=pred<spans[0][1] else "inverted",
                review=True, reason=" ".join(dict.fromkeys(reasons)))


def suggest(words, tags):
    from .sozgrubu import suggest as base
    return refine(words, tags, base(words, tags))
