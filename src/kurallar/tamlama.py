"""Doğal vurgu için ikinci geçiş. Girdiler yazı ve biçimbilim çözümüdür.

İlk sürümün yargı ve odak seçimini koru, seçilen sözcük bir öbeğe aitse
sınırı tamamla. Üretilen BIO dizisi her zaman insan incelemesine açıktır.
"""
import re

from .aralik import spans_from, to_bio
from .kural import _Tag, _lower, _POSS
from .obek import clauses, suggest as base

# Tüm yüzey biçimini eşleştir. "Hiç kimsesiz", "bir şeytan" gibi başlangıçlar yetmez.
_KIMSE = re.compile(r"kimse(?:(?:yi|ye|nin|yle|de|den|ydi|ymiş|dir)|ler(?:i|e|in|le|de|den)?)?")
_SEY = re.compile(r"şey(?:ler)?(?:i|e|yi|ye|le|yle|de|den|in|di|miş|dir|imiz|im|iniz|ini|ine|inde|inden)?")
_STOP = re.compile(r"""[,;:.?!…“”«»"()\[\]]""")
_SURE = set("saniye dakika saat gün gece hafta ay yıl sene süre zaman".split())
_DERECE = {"en", "çok", "pek", "daha", "oldukça", "biraz"}
_BELIRLEYICI = set("bu şu o bir birkaç her bütün tüm bazı birçok hiçbir iki üç dört beş".split())
_SIFAT = set("""küçük büyük eski sıcak soğuk güzel sevimli iyi kötü sarı siyah beyaz kırmızı
    mavi yeşil mor pembe altın tahta ahşap yün taş incili kocaman küçücük iri yüksek ağır
    geniş yaramaz yaşlı minik öte öbür son ilk diğer uzun kısa genç açık kapalı yeni
    süslü topal zavallı ihtiyar koca yakın uzak ön üst alt tatlı rengârenk""".split())
# Başın çekimi çözülemediğinde veya "suyu" hem belirtme hem iyelik olabildiğinde
# yalnız seçili sözcük birliktelikleri için yedek ipucu. Düzenli ekler sağ baştadır.
_KALIP = {
    "satış": ("bedeli", "sözleşmesi", "memuru"), "organ": ("nakli",),
    "açık": ("hava",), "kapalı": ("hava",), "sargı": ("bezi",),
    "döner": ("sermaye",), "özel": ("sektör",), "uzaktan": ("eğitim",),
    "sahanda": ("yumurta",), "kamera": ("şakası",), "yazı": ("kurulu",),
    "baş": ("ağrısı",), "iş": ("birliği", "bölümü"), "çözüm": ("yolu",),
    "hayal": ("kırıklığı", "kırıklıkları"), "su": ("testisi", "birikintisi"),
    "deniz": ("kıyısı", "kabuğu", "kenarı", "kızı", "mavisi"),
    "giriş": ("kapısı",), "bahçe": ("kapısı",), "okul": ("bahçesi", "müdürü", "kapısı"),
    "sınıf": ("öğretmeni",), "resim": ("defteri",), "mercimek": ("çorbası", "köftesi"),
    "taş": ("ev", "köprü", "duvar", "oda", "merdiven"),
    "gece": ("yarısı",), "öğle": ("vakti", "yemeği"), "akşam": ("yemeği",),
    "kız": ("kulesi",), "galata": ("kulesi",), "anne": ("sütü",), "gün": ("ışığı",),
}
for _fruit in "vişne limon elma portakal havuç nar üzüm şeftali meyve".split():
    _KALIP[_fruit] = ("suyu", "suları", "ağacı", "ağaçları")
for _tree in "çam meşe çınar zeytin kiraz armut ceviz".split():
    _KALIP[_tree] = ("ağacı", "ağaçları")

# Özne + iyelikli nesne ayrımı. "Çocuk annesini" tek öbek yapılmaz.
_OZNE = set("""adam kadın genç çocuk kız oğlan baba anne kral padişah adamcağız prens
    prenses ihtiyar nine dede çoban avcı öğretmen müdür ağa komşu bahçıvan köylü
    herkes kimse hiç biri öteki birisi aile kardeş arkadaş insan kedi köpek kurt
    tilki aslan eşek kuş fil horoz fare tavşan yılan karınca kuzu
    delikanlı keloğlan peri hizmetçi yargıç yolcu oduncu çiftçi asker kaplumbağa bey hanım ana
    tekrar sıra sefer an kez vakit zaman süre ay saat gece sabah akşam yarın bugün dün merhaba gelir
    sonra önce artık sonunda bazen hemen işte hep yine var yok değil""".split())
_TAMLAYAN = set("""orman okul sınıf kitap köy ev şehir mutfak bahçe saray oda sokak giriş
    çıkış yatak yemek su yağmur deniz dağ dere ırmak göl gölet nehir ağaç meyve
    taş demir oyun belediye kültür kulüp hizmet gençlik ekip üye üyelik tren tarih
    gezi sahne ses güç şarj çam macera tiyatro patates kutup çakıl hava kapı yol
    pencere kitaplık bilgisayar araba çiçek telefon kış yaz yazı satış""".split())
_SERT_SINIR = {"ve", "veya", "ama", "fakat", "ile", "da", "de", "ki", "bile",
                "dahi", "mi", "mı", "mu", "mü", "ancak", "ise", "ya", "değil", "diye"}
_KISA = {("bir", "türlü"), ("bir", "daha"), ("bir", "arada"), ("bir", "ara"),
         ("bir", "an"), ("bir", "kez"), ("bir", "sürü"), ("az", "önce"),
         ("biraz", "sonra"), ("daha", "önce"), ("daha", "sonra"), ("biraz", "önce"),
         ("yola", "revan"), ("hep", "birlikte"), ("pek", "çok"), ("her", "zaman"),
         ("ne", "zaman"), ("o", "kadar"), ("bu", "kadar"), ("şu", "kadar"),
         ("öğleden", "sonra"), ("sabah", "erken"), ("tam", "tersine")}
_IKILEME = {("el", "ele"), ("baş", "başa"), ("omuz", "omuza"), ("diz", "dize"),
            ("yan", "yana"), ("iç", "içe"), ("göz", "göze"), ("günden", "güne"),
            ("daldan", "dala"), ("baştan", "başa"), ("elden", "ele"), ("içten", "içe"),
            ("peşi", "peşine"), ("ardı", "ardına"), ("boşu", "boşuna"), ("ucu", "ucuna")}
# P3sg ile işaretlenen sözcük kişiye veya bedenine gönderim yapabilir.
_KISISEL = re.compile(
    r"(?:anne|baba|abla|ağabey|abi|amca|dayı|teyze|hala|kardeş|evlat|eş|kız|oğul|oğl|"
    r"göz|ağız|ağz|gövde|ten|kol|bacak|boyn|burun|burn|parmak|parmağ|boğaz|el|baş|yüz)"
    r"s?[ıiuü](?:n[ıiuüae]|n[dDtT][ae]n?|n[ıiuü]n|yla|yle)$")


def _birlesik(x, y, left, head, text):
    """Yalın ad + iyelikli baş. Birbirini izleyen iki adı tek başına kanıt sayma."""
    if "'" in y or "’" in y:
        y = y.replace("’", "'").split("'")[0]
    if any(y.startswith(s) and (y == s or y[len(s):].startswith(
            ("n", "y", "d", "t", "m", "l", "ı", "u", "i", "ü", "a", "e")))
           for s in _KALIP.get(x, ())):
        return "kalıplaşmış ad veya sıfat öbeği"
    # "su testisinin" iyelik + ilgi eki taşır. "su testinin" özne ile
    # tamlayan olabilir. Ünlüyle biten bu adın kaynaştırma sesini ara.
    if ((x == "su" and y == "testinin") or y in {"eskisinden", "burası", "öğleni", "kurulu"}
            or _KISISEL.fullmatch(y) or "Agt" in left.morph or text.startswith(("‘", "’", "'"))):
        return None
    if (not head.morph & {"P3sg", "P3pl"} or head.root == "Verb"
            or "Pron" in head.morph or left.pos != "Noun" or x in _OZNE
            or left.morph & (_POSS | {"Acc", "Dat", "Gen", "Loc", "Abl", "Ins", "A3pl"})
            or left.secondary == "Time"):
        return None
    if x not in _TAMLAYAN and (left.secondary == "ProperNoun" or text[:1].isupper()
                              or left.root != "Noun"):
        return None
    if head.pos == "Noun" or (head.pos == "Verb" and head.root == "Noun"):
        return "belirtisiz ad tamlaması"


def _extension(i, words, w, t, end):
    """i'deki öbeğin hemen solunda tek bir gerekçeli bağ ara."""
    x, y = w[i-1:i+1]
    p, h = t[i-1:i+1]
    if not x or not y or p.count != 1 or h.count != 1 or x in _SERT_SINIR or y in _SERT_SINIR:
        return
    if _STOP.search(words[i-1][-1:]) or _STOP.search(words[i][:1]):
        return
    if (tuple(w[i-2:i]) in {("en", "çok"), ("ilk", "iş")}
            or y in {"var", "yok", "gelecek"} or i+1 < end and w[i+1] in {"var", "yok"}):
        return
    if x == "hiç" and _KIMSE.fullmatch(y):
        return "“hiç kimse” ve çekimli biçimleri"
    if x in {"hiçbir", "her", "bir", "başka", "çok"} and _SEY.fullmatch(y):
        return "belirsizlik bildiren söz öbeği"
    if x == "kendi" and (y.startswith("kendi") or y.startswith("araları")):
        return "dönüşlülük öbeği"
    if (x, y) in _IKILEME:
        return "ekli ikileme"
    if (((x, y) in _KISA and (i+1 == end or y in {"çok", "sürü", "sonra"}))
            or (x == "bir" and w[i:i+2] == ["o", "kadar"] and i+2 <= end)):
        return "kalıplaşmış söz öbeği"
    if (x == y and i+1 == end and p.pos in {"Adverb", "Adjective", "Noun", "Numeral"}
            and p.root != "Verb"):
        return "ikileme"
    if y in {"beraber", "birlikte"} and i+1 == end and "Ins" in p.morph:
        return "birliktelik öbeği"
    if (x in _SURE and y in {"içinde", "içerisinde", "önce", "sonra", "boyunca", "kadar"}
            or x in {"dün", "yarın", "bugün"} and y in {"öğleden", "sabah", "akşam", "gece"}
            or x == "tam" and p.pos != "Verb" and h.pos == "Numeral" and i+1 < end and w[i+1] in _SURE):
        return "zaman öbeği"
    if (x == "derece" and i >= 2 and w[i-2] == "son" and not _STOP.search(words[i-2][-1:])
            and h.pos == "Adjective" and i+1 < end):
        return "sıfatın derecesi"
    if (x in _DERECE and h.pos == "Adjective" and h.root != "Verb" and y not in {"kaç", "hangi", "ne"}
            and i+1 < end and t[i+1].pos in {"Adjective", "Determiner", "Noun", "Numeral"}):
        return "sıfatın derecesi"
    if x == "son" and y == "derece" and i+1 < end:
        return "sıfatın derecesi"
    if y in {"kadar", "o", "bu", "şu"} or x in {"çok", "daha", "en", "pek"}:
        return
    if x in {"bu", "şu", "o"} and y in {"bir", "birkaç", "hiçbir", "her", "bütün"}:
        return
    if y == "önce" and "Abl" not in p.morph:
        return
    if x in {"oğlun", "kızın"} and i+1 < end and not h.morph & _POSS and h.pos == "Noun":
        return
    if x in {"genç", "ihtiyar", "yaşlı"} and h.morph & _POSS and h.morph & {"Acc", "Dat"}:
        return
    if _KISISEL.fullmatch(y) and "Gen" not in p.morph:
        return
    if y in {"bir", "birkaç", "hiçbir"} and p.pos == "Determiner":
        return
    if h.pos in {"Verb", "Adjective", "Noun"}:
        joint = _birlesik(x, y, p, h, words[i-1])
        if joint:
            if joint == "belirtisiz ad tamlaması" and x not in _TAMLAYAN:
                if (i == 2 and w[0] == "bir" and h.morph & {"Acc", "Dat"}
                        or "Gen" in h.morph and not y.endswith(("sının", "sinin", "sunun", "sünün"))
                        or i+1 < end and w[i+1] in {"önce", "sonra"}):
                    return
            return joint
    # Tek başına “çok güzel”de çekirdek güzel. Sıfat zincirini yalnız
    # yüklemden önceki ad veya iyelikli başın parçasıysa uzat.
    if h.pos not in {"Noun", "Numeral", "Determiner", "Adjective"}:
        return
    if h.pos != "Noun" and i+1 == end:
        return
    if y in {"hiç", "daha", "kimse", "önce", "sonra", "beraber", "birlikte", "revan"}:
        return
    if "Gen" in p.morph and any(a.morph & _POSS for a in t[i:end]):
        return "tamlayan ve iyelikli baş"
    if h.root == "Verb" and "Inf3" not in h.morph:
        return
    if y in _SURE and (p.pos == "Numeral" or x in _BELIRLEYICI):
        return "süre ve miktar"
    if h.pos == "Noun" and h.secondary == "ProperNoun" and words[i][:1].isupper():
        return
    if i > 1 and w[i-2] == x and p.pos in {"Adjective", "Adverb"}:
        return
    if x in _SIFAT or (p.pos == "Adjective" and p.root != "Verb"
                       and not words[i-1][:1].isupper() and x not in {"ne", "var", "öyle", "doğru", "tabii"}):
        return "niteleyici ve ad"
    if (p.pos == "Numeral" or x in _BELIRLEYICI and p.pos == "Determiner") and y != "bir":
        return "belirleyici veya sayı ve ad"


def _quote(words, w, t, tags, a, b):
    """Aktarma fiiline komşu kapalı alıntıda tek yüklem varsa iç odağı dene."""
    if w[b-1] == "diye" and b > 1:
        stop = b-1
    elif b < len(w) and w[b] in {"dedi", "demiş", "diyor", "demişti"}:
        stop = b
    else:
        return
    opening = {"”": "“", "»": "«", '"': '"'}.get(words[stop-1][-1:])
    if not opening:
        return
    start = next((j for j in range(stop-1, -1, -1) if words[j].startswith(opening)), None)
    if start is None or start > a or stop-start < 3:
        return
    if any(_STOP.search(word[-1:]) for word in words[start:stop-1]):
        return
    verbs = [j for j in range(start, stop) if t[j].pos == "Verb"]
    if len(verbs) != 1 or verbs[0] > a or t[verbs[0]].root != "Verb":
        return
    inner = base(words[start:stop], tags[start:stop])
    candidates = spans_from(inner["label_ids"])
    if len(candidates) != 1:
        return
    left, right = candidates[0]
    left += start
    right += start
    while left > start and _extension(left, words, w, t, right):
        left -= 1
    if w[left:left+2] in (["bu", "bir"], ["o", "bir"], ["şu", "bir"]):
        left += 1
    if (right-left > 1 and right == verbs[0] and (left, right) != (a, b)
            and not any("Gen" in t[j].morph and t[j+1].root == "Verb" for j in range(left, right-1))):
        return left, right


def suggest(words, tags):
    prior = base(words, tags)
    t = [_Tag.parse(s) for s in tags]
    w = [_lower(s) for s in words]
    spans, reasons = [], []
    sections = clauses(words, t)
    proposals = spans_from(prior["label_ids"])
    for k, (a, b) in enumerate(proposals):
        floor, limit = next((lo, hi) for lo, hi in sections if lo <= a < hi)
        if k+1 < len(proposals):
            limit = min(limit, proposals[k+1][0])
        if spans:
            floor = max(floor, spans[-1][1])
        quoted = _quote(words, w, t, tags, a, b)
        if quoted and quoted[0] >= floor:
            a, b = quoted
            reasons.append("alıntı içindeki yüklemden önce gelen öbek")
        elif b-a == 3 and w[a] == "o" and w[a+1] in {"bir", "hiçbir", "her"} and _SEY.fullmatch(w[a+2]):
            a += 1
            reasons.append("özne zamiri öbeğin dışında")
        else:
            # "Hiç" ya da "kimse"den hangisi seçilmişse aynı öbeği tamamla.
            if b < limit and w[b-1] == "hiç" and _KIMSE.fullmatch(w[b]):
                reason = _extension(b, words, w, t, b+1)
                if reason:
                    reasons.append(reason)
                    b += 1
            while a > floor and w[a] != "hiç":
                reason = _extension(a, words, w, t, b)
                if not reason:
                    break
                reasons.append(reason)
                a -= 1
        spans.append((a, b))
    if not reasons:
        return prior
    return dict(prior, label_ids=to_bio(spans, len(words)), review=True,
                reason="Öbek sınırını kontrol et. " + " · ".join(dict.fromkeys(reasons)) + ".")
