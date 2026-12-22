"""Deyimleşmiş yüklemleri çözümle. Yalnız sözcükler, biçimbilim ve otomatik BIO kullanılır."""
from collections import defaultdict

from .ek import _CUT, _MI, _joined, _left, _verb
from .kural import _POSS, _Tag, _lower
from .aralik import to_labels, to_spans


# Sabit sözcükler ve son eylemin gövdesi. Son sütun gereken olumsuzluğu gösterir.
# "Göz açtı", "göz açtırdı" ve "göz açtırmadı" aynı yapı sayılmaz.
_PATTERNS = (
    ("göz", "açtır", "Neg"), ("göz kulak", "ol", ""), ("göz ardı", "et", ""),
    ("sırt", "çevir", ""), ("sırtını", "dön", ""), ("göz önünde", "bulundur", ""),
    ("gözden", "kaçır", ""), ("göze", "al", ""), ("gözden", "geçir", ""),
    ("gözden", "kaybol", ""), ("göz göze", "gel", ""), ("göz", "dik", ""),
    ("gözü gibi", "bak", ""), ("göz gözü", "gör", "Neg"),
    ("kulak", "ver", ""), ("kulak", "kabart", ""), ("kulak", "as", "Neg"),
    ("kulak", "tıka", ""), ("kulak", "tıkı", ""),
    ("yakayı ele", "ver", ""), ("ele", "ver", ""), ("iş işten", "geç", ""),
    ("dilden dile", "dolaş", ""), ("iş başına", "geç", ""), ("yola", "koyul", ""),
    ("kol", "gez", ""), ("aklına", "gel", ""), ("can", "at", ""),
    ("ağzı", "sulan", ""), ("yüreği", "hopla", ""), ("kafası", "at", ""),
    ("içine", "sindir", ""), ("canı", "sıkıl", ""), ("diz", "çök", ""),
    ("yerine", "getir", ""), ("yol", "aç", ""), ("açığa", "çık", ""),
    ("söz", "geçir", ""), ("sahip", "çık", ""), ("gönül", "ver", ""),
)
_BY_END = defaultdict(list)
for fixed, stem, required in sorted(_PATTERNS, key=lambda x: -len(x[0].split())):
    phrase = fixed.split()
    _BY_END[phrase[-1]].append((phrase, stem, required))

_STOP = {"de", "da", "ki", "ve", "veya", "ya", "bile", "dahi", "diye", "ile",
         "sadece", "yalnızca", "değil", "ise", "ama", "hiçbir", "çünkü", "fakat"}
_ADVERBS = {"hemen", "artık", "tekrar", "sonunda", "hiç", "yine", "birden", "burada",
            "orada", "çok", "hep", "bugün", "dün", "yarın", "asla", "önce", "sonra"}
_MODIFIERS = {"hayati", "bütün", "tüm", "hiçbir", "küçücük", "minik", "yavru", "bazı",
              "birkaç", "her", "iki", "üç"}


def _predicates(words, w, t):
    """Sadece çekimli yüklemler. Birleşik yapıda uzun eşleşmeye öncelik ver."""
    for end in range(1, len(w)):
        if not _verb(t[end]):
            continue
        for fixed, stem, required in _BY_END.get(w[end-1], ()):
            start = end-len(fixed)
            if start < 0 or w[start:end] != fixed or not _joined(words, start, end+1):
                continue
            roots = ("ed", "et") if stem == "et" else (stem,)
            if not w[end].startswith(roots) or required and required not in t[end].morph:
                continue
            # “Yol açmak” gerçek bir yolun açılması da olabilir.
            if fixed == ["yol"] and (start == 0 or "Dat" not in t[start-1].morph):
                continue
            if stem in {"as", "aç", "ol", "et", "al"} and t[end].morph & {"Caus", "Pass"}:
                continue
            if t[end].morph & {"Cond", "Desr"}:
                continue
            yield start, end+1
            break


def _previous(words, w, t, start):
    """Kısa ve açık bir önceki ögeyi bul. Genitif tek başına öge sayılmaz."""
    j = start-1
    if j < 0 or not _joined(words, j, start+1) or w[j] in _STOP or _MI.fullmatch(w[j]):
        return
    if j and _joined(words, j-1, start):
        if (w[j-1:j+1] in (["bir", "türlü"], ["bir", "daha"], ["bir", "anda"])
                or w[j-1] == w[j] and "Opt" in t[j].morph):
            return j-1
    if w[j] in _ADVERBS:
        return j
    tag = t[j]
    if (tag.count != 1 or tag.pos not in {"Noun", "Pronoun"} or "Gen" in tag.morph
            or w[j] in {"arasında", "arasından", "kadar", "üzerine", "içinde"}
            or "PresPart" in tag.morph and j and "Loc" in t[j-1].morph
            or "Dat" in tag.morph and j and t[j-1].pos == "Unknown"
            and w[j-1].endswith(("’ye", "’ya", "'ye", "'ya"))):
        return
    if not tag.morph & {"Dat", "Acc", "Loc", "Ins", "Abl"} and not tag.morph & _POSS:
        # Başta duran tek, açık bir özne. Uzun ve belirsiz sınırlarda öneri korunur.
        if j != 0 and not _CUT.search(words[j-1]):
            return
    a = _left(words, w, t, start)
    if a and "PastPart" in t[a].morph and t[a-1].pos == "Adjective":
        # “meyvesiz dediği bu ağaca” gibi sıfat-fiilin kendi tamamlayıcısı var.
        a -= 1
    while a and w[a-1] in _MODIFIERS and _joined(words, a-1, start):
        a -= 1
    if _joined(words, a, start):
        return a


def refine(words, tags, prior):
    if not words or len(words) != len(tags) or len(words) != len(prior["label_ids"]):
        raise ValueError("Sözcük, çözüm ve etiket sayısı farklı.")
    w = [_lower(x) for x in words]
    t = [_Tag.parse(x) for x in tags]
    spans = to_spans(prior["label_ids"])
    reasons = []
    for start, end in _predicates(words, w, t):
        hits = [[a, b] for a, b in spans if a < end and start < b]
        if len(hits) != 1:
            continue
        a, b = hits[0]
        if not start <= a < b <= end or (a, b) == (start, end):
            continue
        name = " ".join(w[start:end])
        if end < len(w) and _MI.fullmatch(w[end]) and _joined(words, end-1, end+1):
            # “Göz kulak olur musun?” sorusunda sınırı yüklemin tamamına genişlet.
            focus = [start, end]
            reason = f"“{name}” soru ekinden önceki yüklem. Öbeği birlikte kontrol et."
        elif start == 0 or words[start].startswith(("“", "«", '"')) or words[start-1].endswith((":", ".", "!", "?")):
            focus = [start, end]
            reason = f"“{name}” başta bulunan bir yüklem. Deyimi tek öbek olarak kontrol et."
        else:
            left = _previous(words, w, t, start)
            if left is None:
                continue
            focus = [left, start]
            reason = f"“{name}” tek yüklem. Önündeki ögeyi kontrol et."
        keep = [s for s in spans if s != hits[0]]
        if any(x < focus[1] and focus[0] < y for x, y in keep):
            continue
        spans = sorted(keep + [focus])
        reasons.append(reason)
    if not reasons:
        return prior
    return dict(prior, label_ids=to_labels(len(words), spans), review=True,
                reason=" ".join(dict.fromkeys(reasons)))


def suggest(words, tags):
    from .ek import suggest as previous
    return refine(words, tags, previous(words, tags))
