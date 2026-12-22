"""Cümle yazısından tek bir doğal vurgu adayı çıkaran denetlenebilir kurallar.

Her sözcüğün çözümü pos|count|root|secondary|id,id,... biçimindedir.
suggest(words, tags) tek satırı işler. Sadece sözcükler
ve bu sözcüklerin biçimbilimi kullanılır. İnceleme bayrağı öncelik bildirir,
hiçbir sonuç insan onayı değildir. [] kararsızlık, O dizisi vurgusuzluk olur.
"""
from typing import NamedTuple
import re


class _Tag(NamedTuple):
    pos: str
    count: int
    root: str
    secondary: str
    morph: frozenset[str]

    @classmethod
    def parse(cls, tag):
        pos, count, root, secondary, morph = tag.split("|")
        return cls(pos, int(count), root, secondary, frozenset(morph.split(",")))


_WH = set("""kim kimi kime kimden kimde kimin kiminle kimler kimleri kimlere
    ne neyi neye neyden neyle niye neden nasıl niçin nerede nereden nereye nere
    hangi hangisi hangisini hangisine kaç kaçı kaçıncı kaçta kaçtan""".split())
_POSS = {"P1sg", "P2sg", "P3sg", "P1pl", "P2pl", "P3pl"}
_BREAK = re.compile(r"[,.:;?!…]")
_TR = str.maketrans("Iİ", "ıi")


def _lower(word):
    return re.sub(r"^\W+|\W+$", "", word.translate(_TR).lower())


def _start(i, t, w, possible_names):
    """Sağdaki baştan sola yalnızca sınırlı yerel öbekleri genişlet."""
    if t[i].pos == "PostPositive" or (w[i] == "doğru" and i and "Dat" in t[i-1].morph):
        if i == 0 or t[i-1].pos not in {"Noun", "Pronoun"}:
            return None
        i -= 1
    if t[i].pos in {"Verb", "Adjective", "Adverb", "Pronoun", "Numeral"}:
        return i
    if t[i].pos == "Determiner" and w[i] in {"o", "bu", "şu"}:
        return i
    if t[i].pos != "Noun":
        return None
    while i and t[i-1].pos in {"Adjective", "Numeral", "Determiner"} and i-1 not in possible_names:
        i -= 1
    if i and t[i].pos == "Adjective" and w[i-1] in {"en", "daha"}:
        i -= 1
    if i and "Gen" in t[i-1].morph:
        i -= 1
    elif (i and t[i].morph & {"P3sg", "P3pl"} and t[i-1].pos == "Noun"
          and t[i-1].secondary not in {"Time", "ProperNoun"}
          and not t[i-1].morph & (_POSS | {"Loc", "Acc", "Dat", "Abl", "Ins"})):
        # Belirtisiz ad tamlaması ile özne + nesne burada ayırt edilemiyor.
        return None
    return i


def suggest(words, tags):
    """BIO 0=O, 1=B, 2=I. Yüklem ve etiketler özgün sözcük sırasındadır."""
    if len(words) != len(tags):
        raise ValueError("Sözcük ve Zemberek çözüm sayıları farklı.")
    full = [_Tag.parse(tag) for tag in tags]
    index = [j for j, tag in enumerate(full) if tag.pos != "Punct"]
    t = [full[j] for j in index]
    w = [_lower(words[j]) for j in index]
    # Büyük harfli yalın sıfat özel adla karışabilir. Özellikle cümle
    # başında büyük harf bir adın kanıtı değildir. Böyle sınırları denetlet.
    possible_names = {i for i, a in enumerate(t)
                      if a.pos == a.root == "Adjective" and a.morph == {"Adj"}
                      and words[index[i]].lstrip("“‘«’").istitle()}
    n = len(t)
    last = n - 1
    pred = None

    def result(rule, reason, start=None, end=None, review=False):
        labels = []
        if start is not None:
            end = start if end is None else end
            if index[end] - index[start] != end - start:
                return uncertain("Noktalama işareti olası öbeği kesiyor.")
            labels = [0] * len(words)
            labels[index[start]] = 1
            for j in range(index[start] + 1, index[end] + 1):
                labels[j] = 2
        return dict(rule=rule, reason=reason, label_ids=labels, review=review or not labels,
                    predicate=index[pred] if pred is not None else None)

    def uncertain(reason):
        return result("ambiguous", reason)

    def preceding(rule, reason, anchor, review=False):
        if anchor < 1:
            return uncertain("İşaretten önce belirgin bir öge yok.")
        start = _start(anchor-1, t, w, possible_names)
        if start is None:
            return uncertain("Önceki ögenin sınırı biçimbilimden belirlenemiyor.")
        if start-1 in possible_names and t[anchor-1].pos == "Noun":
            reason += " Soldaki büyük harfli sözcük sıfat ya da özel ad olabilir. Öbek sınırını denetle."
            review = True
        return result(rule, reason, start, anchor-1, review)

    if not n:
        return uncertain("Çözümlenecek sözcük yok.")
    if any(tag.count != 1 or tag.pos == "Unknown" for tag in t):
        return uncertain("Tanınmayan sözcük veya aynı konumda birden çok sözcük var.")
    verbs = [i for i, a in enumerate(t) if a.pos == "Verb"]
    cond = [i for i in verbs if t[i].morph & {"Cond", "Desr"}]
    q = [i for i, a in enumerate(t) if a.pos == "Question" and "Ques" in a.morph]
    wh = [i for i, a in enumerate(t) if a.secondary == "QuestionPron" or w[i] in _WH]
    links = [i for i, a in enumerate(t) if a.pos == "Conjunction" and w[i] in {"de", "da", "ki"}]
    has_qmark = any("?" in word for word in words)
    if len(verbs) == 1:
        pred = verbs[0]
    if len(q) + len(wh) + len(links) + len(cond) > 1:
        return uncertain("Birden fazla soru, bağlaç veya koşul odağı yarışıyor.")
    if any(w[i] in {"mi", "mı", "mu", "mü", "de", "da", "ki", "ise"}
           and i not in q + links for i in range(n)):
        return uncertain("Ayrı yazılan sözcüğün bağlaç, soru veya koşul işlevi belirsiz.")
    for i in range(last):
        if (_BREAK.search(words[index[i]]) or index[i+1] != index[i]+1) and not (
                i in cond and "," in "".join(words[index[i]:index[i+1]])):
            return uncertain("Ara noktalama veya ayrı cümle sınırı var.")
    if has_qmark and not (q or wh):
        return uncertain("Soru işareti var ancak odak işareti açık değil.")
    if cond:
        k = cond[0]
        if len(verbs) != 2 or verbs != [k, last]:
            return uncertain("Koşul ile istek kipi veya ana yüklem ayırt edilemiyor.")
        pred = last
        return result("conditional", "Ana yargıdan önceki koşul çekimli sözcük seçildi.",
                      k, review="Desr" in t[k].morph)
    if links and w[links[0]] == "ki":
        k = links[0]
        if len(verbs) > 1:
            if len(verbs) != 2 or verbs[0] != k-1:
                return uncertain("“ki” ile bağlanan yargıların sınırı belirsiz.")
            pred = k-1
        return preceding("ki", "Ayrı yazılan “ki” bağlacından önceki öge aday. Yargıları kontrol et.",
                         k, True)
    if len(verbs) > 1:
        return uncertain("Birden çok çekimli yüklem var.")
    if q:
        k = q[0]
        if not k or (pred is not None and pred < k and k < last):
            return uncertain("Soru eki zaman veya koşul da bildirebilir.")
        if pred is None and k == last:
            pred = k-1
        return preceding("question_particle", "Ayrı yazılan soru ekinden önceki öge seçildi.",
                         k, not has_qmark or pred is None)
    if wh:
        k = wh[0]
        if not has_qmark and t[k].secondary != "QuestionPron":
            return uncertain("Soru, ünlem veya belirsiz zamir kullanımı ayrışmıyor.")
        end = k
        if k < last and w[k] == "ne" and w[k+1] in {"zaman", "kadar", "için"}:
            end += 1
        elif k < last and w[k] in {"kaç", "hangi", "kaçıncı"} and t[k+1].pos == "Noun":
            end += 1
        if pred is None and k == last:
            pred = k
        return result("wh", "Bilgi istenen soru sözcüğü veya soru öbeği seçildi.",
                      k, end, not has_qmark)
    if links:
        k = links[0]
        if k and (w[k-1] in {"belki", "ya", "hem"} or t[k-1].pos == "Verb"):
            return uncertain("“de/da” bağlacı iki yargı veya kalıplaşmış bir yapı kurabilir.")
        return preceding("de_da", "Ayrı yazılan “de/da” bağlacından önceki öge seçildi.",
                         k, pred is None)
    if any(a.root == "Verb" and a.pos != "Verb" for a in t):
        return uncertain("Fiilimsi içeren yapıda öge sınırı belirsiz.")
    if any(a.pos == "Conjunction" for a in t):
        return uncertain("Bağlanan ögeler veya yargılar ayrı odak taşıyabilir.")
    if pred is None:
        head = t[last]
        if n < 2 or not (head.pos in {"Adjective", "Pronoun"} or w[last] in {"var", "yok"}
                         or (head.pos == "Noun" and ("Loc" in head.morph or
                             (n > 2 and t[last-1].pos in {"Adjective", "Determiner"})))):
            return uncertain("Çekimli fiil veya açık bir isim yüklemi bulunamadı.")
        pred = last
        return result("nominal", "İsim cümlesinde yüklemin ana sözcüğü seçildi.",
                      pred, review=head.pos == "Noun" or head.root == "Verb")
    if t[pred].root != "Verb":
        return result("nominal", "Ek fiil almış isim veya sıfat yüklemi seçildi.",
                      pred, review=pred != last)
    if pred == 0:
        return result("initial", "Yüklem başta olduğundan yüklemin kendisi seçildi.",
                      pred, review=n == 1)
    if pred < last:
        return preceding("inverted", "Devrik cümlede yüklemden hemen önceki öge seçildi.", pred, True)
    return preceding("preverbal", "Kurallı fiil cümlesinde yüklemden hemen önceki öge seçildi.", pred)
