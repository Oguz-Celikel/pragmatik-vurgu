"""Bekleyen doğal vurgu önerilerinde yerel odak ve öbek denetimi.

Yalnız sözcükler, biçimbilim ve önceki otomatik BIO önerisi kullanılır.
Her değişiklik insan incelemesi gerektirir. Aralıklar [başlangıç, bitiş).
"""
import re

from .derece import ONE, adjective
from .kural import _Tag, _lower, _POSS
from .aralik import to_labels, to_spans


_CUT = re.compile(r'[,;:!?…\.»”"()\[\]]+[»”"’]*$')
_SHORT_MI = {"mı", "mi", "mu", "mü"}
_MI = re.compile(r'm[ıiuü](?:s[ıiuü]n(?:[ıiuü]z)?|y[ıiuü][mz]|yd[ıiuü]|ym[ıiuü]ş)?')
_CASE = {"Acc", "Dat", "Abl", "Loc", "Ins", "Gen"}
_ONLY = {"sadece", "yalnızca"}
_MODIFIERS = set("bir tek koca büyük küçük diğer yeni eski yüksek ilk son yaşlı o şu bu her".split())
_LOCATION = {"içine", "içinde", "içinden", "altına", "altında", "önünde", "önüne",
             "üzerine", "üzerinde", "arasına", "arasında", "yanına", "yanında"}
_DESTINATION = re.compile(
    r"(?:ev|okul|köy|saray|kasaba|şehir|şehr|orman|pınar|dağ|krallık|krallığ|kent|yer|sınır|"
    r"baş|yan|ön|huzur|kapı|han|bahçe|sahil|hedef|durak|yurt|yurd|ülke|yol|konak|konağ)"
    r"(?:[ıiuü]?[mns]?[ıiuü]?[nz]?[ıiuü]?)?[yn]?[ae]"
)
_ADDITIONAL = set("tane adet şans yarış tabak şeker öğüt lira salkım yıldız tavşan gün hafta dakika ay yıl saat süre defa kere kez".split())
_MOOD = set("mutlu mutsuz pişman üzgün huzurlu memnun şaşkın sevinçli tedirgin rahatsız".split())


def _joined(words, a, b):
    """Öbek içinde virgül, ayrı noktalama veya yeni konuşma başlamasın."""
    return (0 <= a < b <= len(words) and all(_lower(x) for x in words[a:b])
            and not any(_CUT.search(words[i]) or words[i+1].startswith(('“', '"', '«', '(', '—'))
                        for i in range(a, b-1)))


def _verb(tag):
    return tag.pos == tag.root == "Verb" and tag.count == 1 and "Zero" not in tag.morph


def _left(words, w, t, end):
    """Adın açık tamlayanını veya kısa niteleyicisini de al."""
    i = end-1
    while i > 0 and end-i < 5 and _joined(words, i-1, i+1):
        prev = t[i-1]
        if ("Gen" in prev.morph and any(z.morph & _POSS for z in t[i:end])
                or prev.pos == "Numeral" and t[i].pos == "Noun"
                or w[i-1] == "canlı" and i >= 2 and t[i-2].pos == "Numeral"
                or "FutPart" in prev.morph and _POSS & prev.morph and w[i] == "yere"
                or w[i-1] in _MODIFIERS and w[i] not in {"o", "bu", "şu"}
                or prev.pos == "Adjective" and ("Rel" in prev.morph or w[i-1] == "kokulu")
                or "PastPart" in prev.morph and _POSS & prev.morph
                or w[i-1:i+1] == ["mis", "kokulu"]
                or w[i-1] == "deniz" and w[i].startswith("kenarındaki")):
            i -= 1
        else:
            break
    return i


def _edges(words, w, t, a, b):
    """Başın veya niteleyicinin tek başına kaldığı öbekler."""
    n = len(w)
    x = w[a]
    if a and w[a-1] == "tam" and x == "saat" and b > a+1 and t[a+1].root == "Numeral":
        return a-1, b, "Saat bilgisinin kesinliğini bildiren “tam” öbeğe katıldı."
    if a and w[a-1] == "çok" and w[a:b] in (["daha", "fazla"], ["daha", "az"]):
        return a-1, b, "Karşılaştırmanın derecesi miktarla birlikte seçildi."
    if a and w[a-1] in {"günde", "haftada", "ayda", "yılda"} and w[a:b] in (
            ["bir", "kez"], ["bir", "defa"], ["bir", "kere"]):
        return a-1, b, "Zaman aralığı ve tekrar sayısı tek sıklık öbeği."
    if b != a+1:
        return
    if x == "daha" and a >= 2 and w[a-2] == "bir" and w[a-1] in _ADDITIONAL:
        if b == n or _CUT.search(words[a]) or (_verb(t[b]) or w[b] in {"ver", "sohbet"}):
            return a-2, b, "Ek miktar veya süre bildiren “bir … daha” tek öbek."
    if x == "daha" and a and w[a-1] == "biraz" and b < n and _verb(t[b]):
        return a-1, b, "Artışın derecesini bildiren “biraz daha” birlikte seçildi."
    if a and x in _LOCATION:
        head = t[a-1]
        if ("Gen" in head.morph or ("P2sg" in head.morph and "P3sg" in t[a].morph
                and w[a-1].endswith(("ın", "in", "un", "ün"))) or (x in {"arasında", "üzerine"} and head.pos == "Noun"
                and "A3pl" in head.morph and not head.morph & (_CASE | _POSS))):
            return _left(words, w, t, a), b, "İlişki bildiren söz ile onu tamamlayan ad birlikte seçildi."
        if a >= 2 and "Gen" in t[a-2].morph and head.morph & _POSS and x == "önünde":
            return a-2, b, "Yer bildiren sözün iyelik zinciri birlikte seçildi."
    if a and x == "gibi" and b < n and w[b].startswith(("ol", "değil")):
        if "Verb" in t[a-1].morph and t[a-1].morph & {"Fut", "Aor", "FutPart", "AorPart"}:
            return a-1, b, "Benzetme veya olasılık bildiren “gibi” önceki eylemle birlikte seçildi."
    if a and x in {"önce", "sonra"} and t[a-1].pos in {"Noun", "Pronoun"} and "Abl" in t[a-1].morph:
        return _left(words, w, t, a), b, "Öncelik veya sonralık bildiren öbeğin başlangıcını kontrol et."
    if a >= 2 and x in {"beraber", "birlikte"} and w[a-1] == "ile" and t[a-2].pos in {"Noun", "Pronoun"}:
        return _left(words, w, t, a-1), b, "Birliktelik bildiren “ile” ve tamamlayıcısı birlikte seçildi."
    if a and w[a-1] == "kendi" and b < n and w[b] in {"bile", "dahi"} and t[a].morph & _POSS:
        return a-1, b, "“Bile” veya “dahi” öncesindeki iyelikli öbeğe “kendi” katıldı."
    if a >= 3 and w[a-3] in _ONLY and w[a-1] == "ve" and t[a].pos == t[a-2].pos == "Noun":
        if _CASE & t[a-2].morph & t[a].morph:
            return a-2, b, "Sınırlayıcının ardından aynı durum ekli iki bağlı ad birlikte seçildi."
    if x in ONE and b < n:
        if (w[b] in _MOOD and b+1 < n and w[b+1].startswith("ol") and _verb(t[b+1])
                and _joined(words, b, b+2)):
            return a, b+1, "Durum değişikliğinde derecenin hangi sıfata ait olduğunu kontrol et."
        if adjective(w[b], t[b]) and ("Zero" in t[b].morph or t[b].pos == "Adjective") and (
                b+1 == n or _CUT.search(words[b]) or w[b+1] == "diye"):
            return a, b+1, "Tek başına seçilen derece zarfı sıfat yüklemiyle tamamlandı."
    if (a and w[a-1] in ONE and x in _MOOD and b < n and w[b].startswith("ol")
            and _verb(t[b]) and _joined(words, a, b+1)):
        return a-1, b, "Durum değişikliğinde derece zarfı ile sıfat birlikte seçildi."
    if a and t[a].morph & {"Cond", "Desr"} and (
            w[a-1] == "feda" and x.startswith("et") or w[a-1] == "yük" and x.startswith("ol")):
        return a-1, b, "Koşul çekimli birleşik eylemin iki parçası birlikte seçildi."
    if b < n and x == w[b] and ("Opt" in t[a].morph or x in {"vak", "olsa"}):
        return a, b+1, "Ardışık iki sözcüğün tek bir ikileme oluşturup oluşturmadığını kontrol et."

def _questions(words, w, t, a, b):
    """Önce seçili soru öbeğini veya eksik kalan ikinci seçeneği değerlendir."""
    n = len(w)
    if (b == a+1 and a+2 < n and w[a] == w[a+2] and w[a+1] in _SHORT_MI
            and "?" not in words[a+1] and "?" not in words[a+2]
            and (a+3 == n or w[a+3] != "değil") and not _verb(t[a])):
        return a, a+3, "Aynı sözün tekrarı dereceyi güçlendiriyorsa üç sözcüğü tek öbek seç."
    if (a and b == a+1 and w[a-1] == "değil" and _MI.fullmatch(w[a])
            and b < n and w[b] in {"imiş", "idi"} and _joined(words, a-1, b+1)):
        return a-1, a, "Ayrı ek fiil soru ekini tek başına odak yapmaz. Onay sorusunu denetle."
    if (b+2 < n and _MI.fullmatch(w[b]) and _MI.fullmatch(w[b+2]) and w[b+1] != w[b-1] and _joined(words, b-1, b+1)
            and _joined(words, b+1, b+3) and not re.search(r'[?!;:.]', words[b])
            and not any(word in {"hangi", "nasıl", "nasıldı"} for word in w[:a])
            and w[b+1] not in {"de", "da", "ki", "yoksa", "ve", "veya", "değil"}):
        return b+1, b+2, "Seçenekli sorudaki iki karşılığı ayrı ayrı kontrol et.", True
    if (b-a == 3 and b+2 < n and w[a] == w[a+2] and w[b] == w[b+2]
            and _MI.fullmatch(w[a+1]) and _MI.fullmatch(w[b+1]) and words[b-1].endswith(",")):
        return b, b+3, "İki paralel pekiştirmenin her biri tek öbek.", True
    if not any("?" in word for word in words):
        return
    if b == a+1 and w[a:a+2] == ["neyin", "nesi"] and "?" in words[b]:
        return a, b+1, "“Neyin nesi” soru kalıbının iki sözcüğü birlikte seçildi."
    if (b == a+1 and w[a:a+2] == ["nasıl", "bir"] and a+2 < n and t[a+2].root == "Noun"
            and (t[a+2].pos == "Verb" or a+3 < n and _verb(t[a+3]))):
        return a, a+3, "“Nasıl bir” ile niteliği sorulan adı birlikte kontrol et."
    if (b == a+1 and w[a] == "ne" and b+1 < n and w[b] in {"işin", "işiniz"}
            and w[b+1] in {"var", "vardı"} and "?" in words[b+1]):
        return a, b+1, "“Ne işin var” kalıbında soru öbeğinin kapsamını kontrol et."
    # Yalnız aynı sorudaki yerel yanlış odağı değiştir. “Ney çalıyor” çalgı adı olabilir.
    for j in range(max(0, a-1), min(n, b+2)):
        if (a <= j < b or w[j] not in {"nerden", "neymiş", "neydi", "nasılsınız", "nerenden", "ney"}
                or any(re.search(r'[.!?;:]', s) for s in words[min(j, a):max(j, b-1)])):
            continue
        if (j == b and "?" in words[j] and (w[j] in {"neydi", "nasılsınız"}
                or w[j] == "ney" and "P2sg" in t[j-1].morph)
                or j == b+1 and w[b] in {"da", "de"} and w[j] == "neymiş" and "?" in words[j]
                or j == a-1 and w[j] in {"nerden", "nerenden"} and t[a].root == "Verb"
                and any("?" in s for s in words[a:a+3]) and not any(_MI.fullmatch(s) for s in w[a:a+3])):
            return j, j+1, "Çekimli soru sözcüğünü ve sorunun kapsamını kontrol et."
    if (a >= 2 and w[a] == "diye" and w[a-1] == "ney" and "?" in words[a-1]
            and t[a-2].pos == "Noun" and w[a-2].endswith(("ın", "in", "un", "ün"))):
        return a-1, a, "Aktarma sözünden önceki soruda adın karşılığı soruluyor."


def _limited(words, w, t, a, b):
    """Sınırlayıcıdan sonra açık bir yer veya sıklık öbeği ve ayrı bir eylem ara."""
    if b >= len(w) or "?" in "".join(words) or "değil" in w or not _verb(t[b]):
        return
    for j in range(max(0, a-5), a-1):
        if w[j] not in _ONLY or not _joined(words, j, b+1):
            continue
        if (w[j+1] in {"günde", "haftada", "ayda", "yılda"} and a == j+4
                and w[j+2:j+4] in (["bir", "kez"], ["bir", "defa"])):
            return j+1, a, "Sınırlayıcıdan sonraki sıklık öbeğini kontrol et."
        if ("Loc" in t[a-1].morph and t[a-1].pos == "Noun" and "Pass" in t[b].morph
                and t[b-1].pos == "Noun" and not t[b-1].morph & _CASE
                and all(q.pos in {"Noun", "Adjective", "Determiner"} for q in t[j+1:a])
                and w[a-1] not in {"içinde", "dışında", "arasında"}):
            return j+1, a, "“Sadece” veya “yalnızca” yeri sınırlıyor olabilir. Kapsamı kontrol et."


def _predicate(words, w, t, a, b):
    """Varlık, yönelme, sınırlama ve birleşik fiil okumalarını ayır."""
    n = len(w)
    if b != a+1:
        return
    x = w[a]
    if (a and x in {"vardı", "varmış", "varmışlar", "vardılar", "vardık", "vardım"}
            and "Dat" in t[a-1].morph and _DESTINATION.fullmatch(w[a-1])
            and _joined(words, a-1, b) and (_verb(t[a]) or x in {"varmışlar", "vardılar"})
            and (b == n or _CUT.search(words[a]) or w[b] in {"ve", "ama"})):
        return _left(words, w, t, a), a, "“Var” burada ulaşma eylemi olabilir. Yönelme ekli hedefi kontrol et."
    if (x in _ONLY and b < n and _verb(t[b]) and _joined(words, a, b+1)
            and (b+1 == n or _CUT.search(words[b]))):
        return b, b+1, "Sınırlayıcının ardından gelen tek eylem odak adayı."
    if (a >= 3 and w[a-3] in _ONLY and t[a-1].pos == "Noun" and _joined(words, a-3, b)
            and (x == "al" and w[a-2] in {"şu", "o", "bu"}
                 or x in {"var", "varmış", "vardı"} and t[a-2].pos == "Numeral")):
        return a-2, a, "Sınırlayıcıdan sonraki ad öbeğini kontrol et."
    if (a and b+1 < n and w[b] == "ki" and _verb(t[-1]) and w[-2] in {"bile", "dahi"}
            and 1 <= n-b-3 <= 3 and any(w[i:i+2] == ["o", "kadar"] for i in range(max(0, a-5), a))
            and all(tag.pos in {"Noun", "Adjective"} for tag in t[b+1:-2])
            and _joined(words, b+1, n) and "?" not in "".join(words)):
        return b+1, n-2, "“Ki” sonrası ayrı yargıda “bile” öncesindeki öbeği de kontrol et.", True
    if (x in {"kontrol", "iptal", "ara"} and b < n and _verb(t[b]) and _joined(words, a-1, b+1)
            and (w[b].startswith("ver") if x == "ara" else w[b].startswith(("et", "ed")))):
        # Düzeltme karşıtlığında iki seçenekten ikincisi, yardımcı eylemden önce biter.
        neg = [j for j in range(max(1, a-5), a-1) if w[j] == "değil"]
        if (len(neg) == 1 and "Abl" in t[neg[0]-1].morph and "?" not in "".join(words)
                and ("Abl" in t[a-1].morph or w[a-1] in {"nedeniyle", "yüzünden"})
                and not any(k in _ONLY for k in w) and not any(
                    _verb(t[j]) and not (w[j].endswith(('medik', 'madık')) and w[j+1] == 'bir')
                    for j in range(neg[0]+1, a))):
            return neg[0]+1, a, "“Değil” sonrası düzeltme, birleşik yüklemden önce bitiyor."
        if not neg and x != "ara" and t[a-1].pos == "Noun" and t[a-1].morph & ({"Ins", "Acc"} | _POSS):
            return _left(words, w, t, a), a, "Birleşik yüklemi ayırıp hemen önündeki ögeyi kontrol et."
    if (b+2 < n and w[b] == "değil" and "Dat" in t[a].morph & t[b+1].morph
            and t[a].pos == t[b+1].pos == "Pronoun" and "?" not in "".join(words)
            and not any(k in _ONLY for k in w) and _joined(words, a, b+1)):
        return b+1, b+2, "Karşıt yönelme zamirlerinde düzeltme ikinci sözcükte olabilir."
    if (a >= 3 and x.startswith("ol") and _verb(t[a]) and w[a-2] == "değil"
            and (w[a-3], w[a-1]) in {("yararı", "zararı"), ("zararı", "yararı"),
                                      ("faydası", "zararı"), ("zararı", "faydası")}
            and "?" not in "".join(words) and _joined(words, a-1, b)):
        return a-1, a, "Açık karşıtlıkta düzeltilen ikinci ögeyi kontrol et."
    if (a >= 2 and x == "zorunda" and b < n and w[b].startswith("kal") and _verb(t[b])
            and "Inf1" in t[a-1].morph and _joined(words, a-2, b+1) and "?" not in "".join(words)
            and t[a-2].pos == "Noun" and t[a-2].morph & {"Dat", "Acc", "Ins"}
            and w[a-1] not in {"etmek", "olmak", "vermek"}):
        return _left(words, w, t, a-1), a-1, "Zorunluluk bildiren yüklemin önündeki ögeyi kontrol et."
    if (a >= 2 and x == "olsa" and w[a-2:a] == ["zor", "da"] and b+2 == n
            and "Acc" in t[b].morph and _verb(t[b+1]) and _joined(words, a-2, n)):
        return b, b+1, "“Zor da olsa” ödünleme bildiriyor. Ana yargıdaki nesneyi kontrol et."
    if (a == 1 and w[:2] == ["nasıl", "olsa"] and "?" not in "".join(words)
            and n in {4, 5, 6} and _verb(t[-1]) and _joined(words, 0, n)
            and not any(q.pos in {"Verb", "Conjunction", "Question"} for q in t[b:-1])):
        if w[-3:-1] == ["çok", "iyi"]:
            return n-3, n-1, "“Nasıl olsa” kalıbından sonraki ana yargının zarf öbeği aday."
        if "Acc" in t[-2].morph:
            return _left(words, w, t, n-1), n-1, "“Nasıl olsa” kalıbından sonraki ana yargının nesnesi aday."
    if (a == 1 and n >= 8 and w[:2] == ["bana", "kalırsa"] and w[-1].startswith("gerek")
            and "Inf2" in t[-2].morph and t[-3].pos == "Noun" and w[-6:-4] == ["biraz", "daha"]
            and w[-4] in {"fazla", "az"} and "?" not in "".join(words) and _joined(words, n-6, n)):
        return n-6, n-2, "“Bana kalırsa” görüş bildiriyor. Ana yargının miktar öbeğini kontrol et."


def refine(words, tags, prior):
    """Her özgün öbekte en çok bir düzenleme yap. Başka bir odağı asla yutma."""
    if not words or len(words) != len(tags) or len(words) != len(prior["label_ids"]):
        raise ValueError("Sözcük, çözüm ve etiket sayısı farklı.")
    w = [_lower(x) for x in words]
    t = [_Tag.parse(x) for x in tags]
    before = to_spans(prior["label_ids"])
    spans = before.copy()
    reasons = []
    for span in before:
        for rule in (_questions, _edges, _limited, _predicate):
            candidate = rule(words, w, t, *span)
            if not candidate:
                continue
            a, b, reason, *add = candidate
            keep = [s for s in spans if add or s != span]
            if (not _joined(words, a, b) or any(a < end and start < b for start, end in keep)
                    or [a, b] == span):
                continue
            spans = sorted(keep + [[a, b]])
            reasons.append(reason)
            break
    if not reasons:
        return prior
    return dict(prior, label_ids=to_labels(len(words), spans), review=True,
                reason=" ".join(dict.fromkeys(reasons)))


def suggest(words, tags):
    from .derece import suggest as previous
    return refine(words, tags, previous(words, tags))
