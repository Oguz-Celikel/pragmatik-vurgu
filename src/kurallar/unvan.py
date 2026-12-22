"""Ad + ünvan ve iyelikli tamlama sınırları. Aralıklar insan kararlarından bağımsızdır."""
import re

from .kural import _Tag, _lower
from .aralik import to_labels, to_spans

_AFTER = set("""bey hanım efendi usta hoca ağa han paşa çelebi hatun sultan şah reis kaptan
    öğretmen doktor hemşire mühendis müdür başkan beyefendi hanımefendi çavuş onbaşı yüzbaşı
    albay binbaşı amca teyze abla abi ağabey dayı dede nine yenge hala baba ana bacı
    kral kraliçe prens prenses kız""".split())
_BEFORE = set("""doktor öğretmen avukat mimar profesör mühendis yüzbaşı komutan kaptan
    kral kraliçe prens prenses padişah sultan şah hacı hoca""".split())
_STOP = set("""ve ile de da dahi bile için gibi ama fakat ancak ya veya hem ne mi mı mu mü
    bu şu o ben bana sen biz siz onlar onu sana sizi bizi ona herkes kimse kim hangi nerede
    sadece yalnız tam en çok hiç yine bile artık sonra önce burada orada dün bugün yarın erken
    son ilk az her bir iki üç bütün tüm birçok başka gerçek ey ah eyvah hey aman işte birden
    iyi büyük güzel küçük yaşlı genç eski yeni sayın sevgili zavallı merhaba neden peki
    hani ayrıca gelin yok var diye hemen sonunda hiçbiri diğer aslında sahne al bak
    masalı hikâyesi hikayesi okulu binası""".split())
# Başlık içinde sıfatın ad olması veya çekim çözümünün hatalı olması yaygın.
# Sınır ipuçlarını birleştir, ProperNoun tek başına zorunlu değildir.
_SUFFIX = re.compile(r"[’'ʼ‘]")
_GEN = {"in", "ın", "un", "ün", "nin", "nın", "nun", "nün"}
_UNMARKED = {"beyin", "hanımın", "ustanın", "paşanın", "hocanın", "ağanın", "efendinin"}
_LOW = {"usta", "hoca", "öğretmen", "amca", "teyze", "abla", "abi", "ağabey", "dayı", "dede", "nine"}
_ALL = _AFTER | _BEFORE | _UNMARKED
_COMP = set("en çok daha pek oldukça küçük büyük tek ilk son güzel minik eski yeni".split())
_CUTOFF = {"ve", "ile", "mi", "mı", "mu", "mü", "da", "de", "ise", "dahi", "bile",
           "bugün", "dün", "yarın", "kim", "ne", "için", "gibi", "bir", "hem", "sonra",
           "önce", "artık", "yine", "var", "yok", "diye", "hangi", "nerede"}
_POSS = {"P3sg", "P3pl"}
_REASON = "Kişi adıyla ünvanı ve varsa bağlı iyelikli adı birlikte kontrol et."


def possible(words):
    """Yalnız sözcüklere göre ucuz ön eleme."""
    return len(words) > 1 and any(
        (_cap(word) and _parts(_lower(word))[0] in _ALL)
        or (j and _cap(words[j-1]) and _lower(word) in _LOW)
        for j, word in enumerate(words))


def _cap(s):
    return s.lstrip("«“‘\"'(-—–")[:1].isupper()


def _linked(words, j):
    return (0 < j < len(words) and words[j-1][-1:].isalpha() and words[j][:1].isalpha())


def _parts(w):
    base, *extra = _SUFFIX.split(w, maxsplit=1)
    return base, extra[0] if extra else ""


def _name(words, w, i, *, inflected=False):
    base, suffix = _parts(w[i])
    return (_cap(words[i]) and len(base) >= 2 and base.isalpha() and base not in _STOP
            and not (words[i].endswith(".") and re.fullmatch("[ivxl]+", base))
            and (not suffix or inflected or suffix == "a" and base.endswith("i")))


def _possessed_end(words, w, t, start):
    """Tamlayan → kısa niteleyiciler → iyelikli baş. Ara söz ve parçacıkta dur."""
    end = start
    for _ in range(3):
        for j in range(end, min(len(w), end + 5)):
            if not _linked(words, j) or w[j] in _CUTOFF or _cap(words[j]):
                return end
            head = t[j]
            if w[j] in _COMP or (head.pos == "Adjective" and head.root != "Verb"
                                 and not head.morph & _POSS):
                continue
            # “kızı” bazen belirtme durumu olarak çözümlenir.
            if (head.root == "Noun" and (head.morph & _POSS or
                    "Acc" in head.morph and w[j].endswith(("ı", "i", "u", "ü")))):
                end = j + 1
                if "Gen" in head.morph:
                    break
            return end
        else:
            return end
    return end


def title_spans(words, tags):
    """Özgün sözcüklerde ayrık [başlangıç, bitiş) aralıkları. Cümle odağı bağımsızdır."""
    if len(words) != len(tags):
        raise ValueError("Ünvan için sözcük ve çözüm sayıları farklı.")
    if not possible(words):
        return []
    w, t = list(map(_lower, words)), list(map(_Tag.parse, tags))
    found = set()
    for j, token in enumerate(w):
        title, suffix = _parts(token)
        missing_mark = title in _UNMARKED
        if (title in _AFTER or missing_mark) and _linked(words, j) and _name(words, w, j-1):
            if not _cap(words[j]):
                # “Mehmet usta bir marangozdu” içinde usta sıfat olabilir.
                if (title not in _LOW or t[j-1].secondary != "ProperNoun"
                        or not _linked(words, j+1) or t[j+1].pos not in {"Verb", "Question"}):
                    continue
            if w[j-1] in _BEFORE and title in _BEFORE:
                continue
            if (title in _BEFORE and not suffix and _linked(words, j+1)
                    and _name(words, w, j+1, inflected=True) and title != "sultan"):
                continue
            if title == "kız" and j+1 < len(w) and _cap(words[j+1]):
                continue
            lo = j-1
            while (lo > 0 and j-lo < 4 and _linked(words, lo) and _name(words, w, lo-1)
                   and w[lo-1] not in _AFTER - _BEFORE
                   and (w[lo-1] in _BEFORE or t[lo-1].secondary == "ProperNoun"
                        or t[lo-1].pos == "Unknown" or "With" in t[lo-1].morph)):
                lo -= 1
            end = j+1
            if suffix in _GEN or missing_mark:
                end = _possessed_end(words, w, t, end)
                if missing_mark and end == j+1:
                    continue
            elif title == "sultan" and _linked(words, end) and _name(words, w, end, inflected=True):
                end += 1
            found.add((lo, end))
        if (title in _BEFORE and not suffix and _cap(words[j]) and _linked(words, j+1)
                and _name(words, w, j+1, inflected=True)):
            base, ending = _parts(w[j+1])
            if base in _BEFORE or base in _AFTER and base != "hanım":
                continue
            if j and _linked(words, j) and w[j-1] in {"var", "yok"}:
                continue
            end = j+2
            if ending in _GEN:
                # “Kraliçe Alura’nın seçimini onayladı” iki kişi olabilir.
                continue
            found.add((j, end))
    # Doktor Ayşe Hanım gibi iç içe adaylarda en geniş aralığı tut.
    spans = []
    for a, b in sorted(found, key=lambda span: (span[0], -span[1])):
        if not spans or a >= spans[-1][1]:
            spans.append((a, b))
    return spans


def extend(labels, groups, words=None):
    """Yalnız seçilmiş odağın sınırını düzelt. İki ayrı B etiketini birleştirme."""
    chosen = to_spans(labels)
    for left, right in groups:
        hits = [i for i, (a, b) in enumerate(chosen) if a < right and left < b]
        if len(hits) != 1:
            continue
        j = hits[0]
        a, b = chosen[j]
        if left <= a < right:
            chosen[j] = [left, max(b, right)]
    if words and len(groups) >= 2:
        w = list(map(_lower, words))
        for (a, b), (c, d) in zip(groups, groups[1:]):
            if c != b+1 or not _linked(words, c) or not _linked(words, b):
                continue
            if (w[b] == "ve" and [c,d] in chosen and not any(i < c and j > a for i,j in chosen)):
                chosen[chosen.index([c,d])] = [a,d]
        # “Ali Bey mi, Ayşe Hanım mı?” iki açık seçenek içerir.
        for (a, b), (c, d) in zip(groups, groups[1:]):
            if (c == b+1 and d < len(w) and words[b].endswith(",") and "?" in "".join(words[d:])
                    and w[b] in {"mı","mi","mu","mü"} and w[d] in {"mı","mi","mu","mü"}
                    and [a,b] in chosen and not any(i < d and j > c for i,j in chosen)):
                chosen.append([c,d])
                chosen.sort()
    return to_labels(len(labels), chosen)


def suggest(words, tags):
    from .deyim import suggest as previous
    prior = previous(words, tags)
    labels = extend(prior["label_ids"], title_spans(words, tags), words)
    if labels == prior["label_ids"]:
        return prior
    return dict(prior, label_ids=labels, review=True, reason=_REASON)
