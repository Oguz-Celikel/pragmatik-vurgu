"""Çekim edatları ve ilişkili zaman öbekleri. Aralıklar sözcük tabanlı [a,b).

Bir yapının bulunması kendi başına cümle odağı olduğu anlamına gelmez.
Aday çıkarıcı yalnız metni ve biçimbilimi kullanır. Düzenleyici ise ayrıca
önceki otomatik öneriyi görür. İkisi de kullanıcı kararlarını okumaz.
"""
from .ek import _joined
from .kural import _lower, _Tag, _POSS
from .unvan import title_spans

_DAT = {"göre", "doğru", "dek", "değin", "rağmen", "karşın", "karşı", "ilişkin"}
_ABL = {"beri", "ötürü", "dolayı"}
_TIME = {"önce", "sonra"}
_MARKS = _DAT | _ABL | _TIME | {"gibi", "kadar", "için", "üzere"}
_UNITS = set("saniye dakika saat gün gece hafta ay yıl sene süre zaman an vakit yıllar günler aylar".split())
_NONFINITE = {"PastPart", "FutPart", "PresPart", "Inf1", "Inf2", "Inf3"}
_QUANTITY = {"az", "biraz", "daha", "çok", "hemen", "ilk", "epey", "epeyce"}
_CASE = {"Acc", "Abl", "Dat", "Loc", "Ins"}
_BOUNDARY = {"ve", "ya", "ama", "ile", "fakat", "da", "de", "ki", "ise", "sonra", "önce"}
_SPEECH = ("söyle", "söylü", "konuş")


def possible(words):
    return any(_lower(token) in _MARKS for token in words[1:])


def _fits(w, t, i):
    x, mark = w[i-1], w[i]
    h = t[i-1]
    if x in _BOUNDARY or h.pos in {"Punct", "Conjunction", "Question", "PostPositive"}:
        return False
    if mark in _DAT:
        if mark == "doğru":
            # "Bana doğru söyledi", "doğru dürüst" ve "bu doğru mu?"
            following = w[i+1] if i+1 < len(w) else ""
            if following.startswith(_SPEECH + ("dürüst", "cevap", "bilgi")):
                return False
            if x in {"yukarı", "aşağı", "ileri", "geri"}:
                return True
        return "Dat" in h.morph
    if mark in _ABL:
        return "Abl" in h.morph
    if mark in _TIME:
        # “Biraz sonra” bağımsız zaman ifadesi. Edat kaybına girmesin.
        return ("Abl" in h.morph or
                (mark == "önce" and h.root == "Verb" and
                 ("WithoutHavingDoneSo" in h.morph or x.endswith(("meden", "madan")))))
    if mark == "üzere":
        return "Inf1" in h.morph
    if mark == "kadar" and "Dat" in h.morph:
        return True
    if mark == "gibi" and (h.morph & {"Narr", "Aor", "Prog1", "Fut"} or x in {"var", "yok"}):
        return True
    if h.root == "Verb" and h.morph & _NONFINITE:
        # “ısırdığı” bazen Adjective, bazen Noun + Acc olarak çözümlenir.
        return not h.morph & {"Abl", "Dat", "Loc", "Ins"}
    if x in {"bu", "şu", "o", "ne", "kim", "herkes", "hiçbiri"}:
        return True
    return (h.pos in {"Noun", "Pronoun", "Numeral"} and
            (not h.morph & _CASE or h.morph & _CASE == {"Acc"} and x.endswith(("ı", "i", "u", "ü"))))


def _left(words, w, t, i, titles):
    """Fiilimsiye otomatik olarak bütün nesnelerini bağlama. Adın tamlayanını koru."""
    from .sozgrubu import _grow

    head = t[i-1]
    if i > 1 and w[i-2] == w[i-1]:
        # “Sonbahar sonbahar gibi geçmemiş.” İlk ad özne olabilir.
        return i-1
    if i > 1 and head.root == "Verb" and _joined(words, i-2, i+1):
        from .obek import compound
        if (w[i-1].startswith(("olduğ", "olduk")) and
                (t[i-2].pos == "Adjective" and t[i-2].root != "Verb" or w[i-2] == "tatlı")):
            return i-2
        if compound(w[i-2], w[i-1]) or (w[i-2] == "doğru" and w[i-1].startswith(_SPEECH)):
            return i-2
    if head.root == "Verb" or head.pos == "Verb" or w[i-1] in {"var", "yok"}:
        return i-1
    if i in titles:
        return titles[i]
    a = i-1
    if i > 1 and w[i-2] in {"sağ", "sol"} and head.morph & _POSS:
        a -= 1
    if i > 1 and w[i-2] == "kız" and w[i-1].startswith("kardeş"):
        a = i-2
    if i > 1 and w[i-2] == "bizim" and head.pos == "Noun":
        a = i-2
    if head.pos == "Noun":
        # Örneğin “testinin ağzına kadar”, “gün ışığı gibi”, “bu küçük çocuk için”.
        a = _grow(a, i, 0, words, w, t, [])
        if a and "Gen" in t[a-1].morph and head.morph & _POSS:
            a -= 1
        if a in titles:
            a = titles[a]
    # Bir edatın ardından başlayan grup o edatı kendisine çekmesin.
    while a < i-1 and (w[a] in _MARKS - {"karşı"} or w[a] in _BOUNDARY):
        a += 1
    return a if _joined(words, a, i+1) else i-1


def edat_spans(words, tags):
    if len(words) != len(tags):
        raise ValueError("Edat için sözcük ve çözüm sayıları farklı.")
    if not possible(words):
        return []
    w = list(map(_lower, words))
    t = list(map(_Tag.parse, tags))
    titles = {b: a for a, b in title_spans(words, tags)}
    groups = []
    for i, mark in enumerate(w):
        if (not i or mark not in _MARKS or not _joined(words, i-1, i+1)
                or not _fits(w, t, i)):
            continue
        a = _left(words, w, t, i, titles)
        if groups:
            a = max(a, groups[-1][1])
        if a < i:
            groups.append((a, i+1))
    return groups


def _reason(mark):
    if mark == "gibi":
        return "“Gibi”yi önceki unsurla birlikte oku. Hemen ardından gerçekleşen bir eylem veya benzetme olabilir."
    if mark == "doğru":
        return "Yön veya zaman bildiren “doğru” önceki ögeye bağlı. Sonraki ögeyi ayrı değerlendir."
    if mark in _TIME:
        return "Zaman ilişkisini kontrol et. Bağımsız kullanılan “önce” veya “sonra” önceki isme bağlanmaz."
    return f"“{mark}” ile ona bağlı sözcüklerin tek öbek oluşturup oluşturmadığını kontrol et."


def refine(words, tags, prior, groups=None):
    from .aralik import to_labels, to_spans

    if len(words) != len(tags) or len(words) != len(prior["label_ids"]):
        raise ValueError("Edat denetiminde sözcük ve BIO sayıları uyuşmuyor.")
    if not possible(words):
        return prior
    if groups is None:
        groups = edat_spans(words, tags)
    w = list(map(_lower, words))
    chosen = to_spans(prior["label_ids"])
    reasons = []
    for left, right in groups:
        hits = [k for k, (a, b) in enumerate(chosen) if a < right and left < b]
        if len(hits) != 1:
            continue  # Ayrı vurguları birleştirme veya yeni odak icat etme.
        k = hits[0]
        a, b = chosen[k]
        mark = w[right-1]
        if left <= a < b == right and a > left:
            chosen[k] = [left, right]
        elif (left <= a < b == right-1 and
              (w[a] in {"kim", "ne", "kimin", "kime", "kimden"} or
               right < len(w) and w[right] in {"mı", "mi", "mu", "mü", "de", "da"})):
            chosen[k] = [left, right]
        elif mark == "doğru" and a == right-1 and b > right:
            # “ormana doğru yol almış”ta birleşik eylemi, “öğlene doğru
            # kocaman bir balık”ta sonraki nesneyi ayır.
            if (b == right+1 and b < len(w) and
                    ((w[right] == "yol" and w[b].startswith("al")) or
                     (w[right] == "ateş" and w[b].startswith(("et", "ed"))))):
                chosen[k] = [left, right]
            else:
                chosen[k] = [right, b]
        else:
            continue
        reasons.append(_reason(mark))
    # “Kurt önce sustu” örneğinde geçerli bir zaman tamamlayıcısı yoktur.
    ends = {b for _, b in groups}
    for k, (a, b) in enumerate(chosen):
        if (b-a > 1 and w[b-1] == "doğru" and b < len(w) and w[b].startswith(_SPEECH)
                and "Dat" in _Tag.parse(tags[b-2]).morph and _joined(words, b-2, b+1)):
            chosen[k] = [b-1, b]
            reasons.append("“Doğru söylemek”te doğruluk bildiren sözcük, yön bildiren bir edat değildir.")
        if (b-a > 1 and w[b-1] in _TIME and b not in ends and w[b-2] not in _UNITS | _QUANTITY
                and _Tag.parse(tags[b-2]).pos == "Noun" and _joined(words, b-2, b)
                and _Tag.parse(tags[b-2]).secondary != "Time"):
            chosen[k] = [b-1, b]
            reasons.append(_reason(w[b-1]))
    if not reasons:
        return prior
    return dict(prior, label_ids=to_labels(len(words), chosen), review=True,
                reason=" ".join(dict.fromkeys(reasons)), rule="postposition")


def suggest(words, tags):
    from .unvan import suggest as previous
    return refine(words, tags, previous(words, tags))
