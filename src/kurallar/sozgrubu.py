"""Ek söz grubu kuralları. Girdi yalnızca metin ve biçimbilimdir.

İlk geçişin yargı ve odak adayını bul. Kısa ve açık yapıları yerel
olarak tamamla. Bütün değişiklikler inceleme bekleyen birer öneridir.
"""
import re

from .aralik import spans_from, to_bio
from .kural import _Tag, _lower, _POSS
from .obek import clauses, compound, qparticle, nominal
from .tamlama import suggest as first, _extension, _STOP, _SURE, _SIFAT

_CASE = {"Abl", "Acc", "Dat", "Loc", "Gen", "Ins"}
_UNIT = set("kilo kilogram gram ton bardak çuval sepet torba kutu demet avuç tane adet çift parça dilim deste paket sürü".split())
_TIME = _SURE | {"akşam", "sabah", "günü", "sabahı", "akşamı", "gecesi"}
_TITLE = {"bey", "hanım", "paşa", "efendi", "ağa", "dede", "amca", "teyze", "baba", "sultan"}
_PRED = {"yola": "düş", "özür": "dile", "haber": "sal"}
_REPEAT = {"yavaş", "hızlı", "ağır", "usul", "teker", "birer", "sık", "sessiz", "uzun"}
_PET = {"kurt", "kedi", "köpek", "kuş", "aslan", "ayı", "tavşan", "tilki", "eşek"}


def _linked(i, words, t):
    """i-1 ile i arasında sözcük dışı simge veya noktalama olmamalı."""
    return (0 < i < len(words) and t[i-1].count == t[i].count == 1
            and "Punct" not in {t[i].pos, t[i-1].pos}
            and not _STOP.search(words[i-1][-1:]) and not _STOP.search(words[i][:1]))


def _predicate(left, right):
    return compound(left, right) or left in _PRED and right.startswith(_PRED[left])


def _attach(i, end, words, w, t):
    x, y = w[i-1:i+1]
    p, h = t[i-1:i+1]
    if not _linked(i, words, t) or not x or not y:
        return
    if (re.split("['’]", y)[0] in _TITLE and words[i][:1].isupper()
            and words[i-1][:1].isupper() and (p.secondary == "ProperNoun" or x == "ali")):
        return "özel ad ve unvan"
    if (words[i][:1].isupper() and words[i-1][:1].isupper()
            and p.secondary == "ProperNoun" and not _CASE & p.morph
            and (y.startswith(("müzesi", "müzeleri", "üniversitesi", "kulesi"))
                 or i+1 < end and w[i+1].startswith(("müzesi", "müzeleri", "üniversitesi")))):
        return "kurum veya yapı adı"
    if (x in {"ertesi", "evvelki"} and y in _TIME or x == "az" and y == "sonra"
            or y == "önce" and x.endswith(("meden", "madan")) and p.root == "Verb"
            or x == "saat" and h.root == "Numeral"
            or x in {"kez", "defa", "kere"} and y == "daha"
            or y in {"kez", "defa", "kere"} and (p.pos == "Numeral" or x == "bir")):
        return "zaman veya tekrar bildiren öbek"
    if i+1 == end and (y == "doğru" and ("Dat" in p.morph or x in {"aşağı", "yukarı"})
            or y == "gibi" and p.pos in {"Noun", "Pronoun"} and not p.morph & _CASE
            or y == "üzere" and "Inf1" in p.morph):
        return "edat ve tamamlayıcısı"
    if (x == "ay" and y.startswith("ışığı") or x == "kar" and y.startswith("tanesi")
            or x in _PET and y in {"yavrusu", "yavruları"}):
        return "belirtisiz ad tamlaması"
    if ("Gen" in p.morph and h.root == "Noun" and h.pos == "Verb" and _POSS & h.morph):
        return "iyelikli isim yüklemi ve tamlayanı"
    if ("Inf2" in p.morph and not _CASE & p.morph and y in {"saati", "günü", "vakti", "zamanı", "sırası"}
            or "Dat" in p.morph and h.morph & {"Inf1", "Inf2"} and i+1 < end
            and not h.morph & _POSS and y not in _SIFAT):
        return "isim-fiil öbeği"
    if (x in _UNIT and i >= 2 and (w[i-2] == "bir" or t[i-2].pos == "Numeral")
            and _linked(i-1, words, t) and h.pos in {"Noun", "Adjective"}
            and not h.morph & _CASE or y in _UNIT and (p.pos == "Numeral" or x == "bir")):
        return "miktar ve ölçü öbeği"
    if x == y and i+1 == end and (x in _REPEAT or x.endswith(("a", "e")) and p.root == "Verb"):
        return "ikileme"
    if x == "köylü" and h.morph & {"Acc", "Dat"} or y == "saat" and end > i+1:
        return
    return _extension(i, words, w, t, end)


def _grow(a, b, lo, words, w, t, reasons):
    while a > lo:
        reason = _attach(a, b, words, w, t)
        if not reason:
            break
        reasons.append(reason)
        a -= 1
    return a


def _question_end(a, hi, words, w, t):
    """Soru sözcüğünün sağında bağlı bir baş ara, ilk bağımsız ögede dur."""
    if a+1 >= hi or not _linked(a+1, words, t):
        return a+1
    x, y = w[a:a+2]
    if (x == "ne" and y in {"ile", "diye", "renk", "zaman", "için", "gibi", "tür"}
            or x == "kimin" and y in {"için", "gibi", "yanında", "yerine", "yüzünden"}):
        return a+2
    if x == "ne" and y == "kadar":
        start = a+2
    elif x in {"kaç", "kaçıncı", "hangi", "kimin"}:
        start = a+1
    else:
        return a+1
    end = start
    for i in range(start, min(start+6, hi)):
        if not _linked(i, words, t) or w[i] in {"var", "yok", "değil", "önce", "sonra", "bile", "de", "da"}:
            break
        h = t[i]
        if end == start and ((x == "kaç" and w[i] in _UNIT)
                             or h.pos == "Adjective" and x != "ne"):
            continue
        if h.pos != "Noun" or h.secondary == "ProperNoun" and words[i][:1].isupper():
            break
        if x == "kimin" and end == start and not h.morph & _POSS:
            if i+1 >= hi or not t[i+1].morph & _POSS or not _attach(i+1, i+2, words, w, t):
                break
            continue
        if end > start:
            if not _attach(i, i+1, words, w, t):
                if ("Gen" in t[end-1].morph and i+1 < hi and _linked(i+1, words, t)
                        and _POSS & t[i+1].morph and _attach(i+1, i+2, words, w, t)):
                    end = i+2
                break
        end = i+1
        if h.morph & (_CASE - {"Gen"}) or w[i] in {"kez", "kere", "defa"}:
            break
    return end


def _special(lo, hi, a, b, words, w, t, tags):
    """Soru görünümündeki bağlaçlar ve söylem kalıpları."""
    if w[a] == "ne" and "?" not in " ".join(words[lo:hi]):
        pair = [i for i in range(lo, hi) if w[i] == "ne"]
        if (len(pair) == 2 and pair[1] >= pair[0]+2 and pair[1]+2 < hi
                and w[pair[1]+1] == "de" and not any(_STOP.search(s[-1:]) for s in words[pair[0]:hi-1])):
            if nominal(w[hi-1]):
                return hi-1, hi, "olumsuz sıralama ve isim yüklemi"
            if t[hi-1].pos == "Verb" and all(x.pos != "Verb" for x in t[pair[0]:hi-1]):
                # “Ne tilki ne de kurt üzümlere ulaşmayı ...” içinde nesneyi yutma.
                end = pair[1]+2
                while end < hi-2 and t[end].pos in {"Adjective", "Determiner", "Numeral"} and w[end] != "o":
                    end += 1
                return pair[0], end+1, "“ne … ne de” ile bağlanan ögeler"
    if (a == lo and hi-lo >= 4 and tuple(w[lo:lo+2]) in
            {("belki", "de"), ("yine", "de"), ("öyle", "ki"), ("ne", "olur")}
            and _linked(lo+1, words, t)):
        inner = spans_from(first(words[lo+2:hi], tags[lo+2:hi])["label_ids"])
        if len(inner) == 1:
            i, j = inner[0]
            return lo+2+i, lo+2+j, "giriş kalıbından sonraki yargı"
    if (b-a == 2 and w[b-1] == "diye" and words[a][0] in "“«\"" and words[a][-1] in "”»\""):
        return a, a+1, "aktarılan tek sözcük"
    if a+1 == b and b < hi and t[b].pos == "Verb" and _linked(b, words, t) and _predicate(w[a], w[b]):
        if a == lo:
            return a, b+1, "baştaki birleşik yüklem"
        if _linked(a, words, t) and t[a-1].pos not in {"Conjunction", "Verb"}:
            return a-1, a, "birleşik yüklemden önceki öge"
    if (a+1 == b and a > lo and b < hi and qparticle(w[b], t[b]) and _linked(a, words, t)
            and _predicate(w[a-1], w[a])):
        return a-1, b, "soru ekinden önceki birleşik yüklem"


def _refine(lo, hi, a, b, words, w, t, tags, reasons):
    special = _special(lo, hi, a, b, words, w, t, tags)
    if special:
        a, b, note = special
        reasons.append(note)
        if w[a] == "ne" or b-a > 1:
            return a, b
    if w[a] in {"ne", "kimin", "hangi", "kaç", "kaçıncı"} and w[a:b] != ["ne", "olur"]:
        end = _question_end(a, hi, words, w, t)
        if end > b:
            reasons.append("soru sözcüğü ve bağlı olduğu öbek")
            b = end
        return a, b

    # Bir bağlacın iki yanında aynı görevdeki yalın adları birlikte değerlendir.
    if (a >= lo+2 and w[a-1] in {"ve", "ile"} and _linked(a-1, words, t) and _linked(a, words, t)
            and (t[a-2].pos == "Noun" or w[a-2] == "ali") and t[b-1].pos == "Noun"
            and w[a-2] not in {"gelir", "geçmiş", "var", "yok", "olur", "yapar"}
            and not t[a-2].morph & _CASE and not t[b-1].morph & _CASE
            and (w[a-1] == "ve" or (words[a-2][:1].isupper() and words[a][:1].isupper()))):
        a -= 2
        reasons.append("bağlaçla sıralanan adlar")
    left = _grow(a, b, lo, words, w, t, reasons)
    if left+2 < b and (w[left:left+2] == ["bir", "türlü"]
                       or w[left] in _REPEAT and w[left] == w[left+1]):
        left += 2
        reasons.append("önceki zarfı ad öbeğinden ayır")
    if (left+1 < b and w[left] == "köylü" and t[left+1].morph & {"Acc", "Dat"}):
        left += 1
        reasons.append("olası özneyi nesne veya yer tamlayıcısından ayır")
    if left+2 < b and w[b-1] in _SURE:
        start = b-1
        while start > left and t[start-1].pos == "Numeral":
            start -= 1
        if left < start < b-2 and w[start-1] not in {"tam", "yaklaşık", "son", "ilk"}:
            left = start
            reasons.append("sayı ve süre")
    return left, b


def suggest(words, tags):
    prior = first(words, tags)
    t = list(map(_Tag.parse, tags))
    w = list(map(_lower, words))
    initial = spans_from(prior["label_ids"])
    sections = clauses(words, t)
    spans, reasons = [], []
    for num, (a, b) in enumerate(initial):
        lo, hi = next((lo, hi) for lo, hi in sections if lo <= a < hi)
        if spans:
            lo = max(lo, spans[-1][1])
        if num+1 < len(initial):
            hi = min(hi, initial[num+1][0])
        # Yalnız virgülle ayrılmış, iki açık soru eki olan seçenekler.
        q = [i for i in range(lo, hi) if qparticle(w[i], t[i])]
        if (len(q) == 2 and q[0] == b and q[0]+1 < q[1] and words[q[0]].endswith(",")
                and "?" in words[q[1]] and not any(x.pos == "Punct" for x in t[q[0]+1:q[1]])):
            spans.append(_refine(lo, q[0], a, b, words, w, t, tags, reasons))
            a, b = q[1]-1, q[1]
            lo = q[0]+1
            reasons.append("iki ayrı soru seçeneği")
        spans.append(_refine(lo, hi, a, b, words, w, t, tags, reasons))
    if spans == initial:
        return prior
    return dict(prior, label_ids=to_bio(spans, len(words)), review=True,
                extra_questions=len(spans)-len(initial),
                reason="Öbek sınırını kontrol et. " + " · ".join(dict.fromkeys(reasons)) + ".")
