"""Konuşma dilindeki kısalmaların sözcük sayısını koruyan alt kümesi."""
import re

from .kural import _Tag, _lower


# İlk sütun, işitilen son ekin -yo bölümünden sonra gelen kısım.
_EK = {"": "", "m": "um", "n": "sun", "sun": "sun", "z": "uz", "k": "uz",
       "nuz": "sunuz", "sunuz": "sunuz", "lar": "lar", "du": "du", "dum": "dum",
       "dun": "dun", "duk": "duk", "dunuz": "dunuz", "lardı": "lardı",
       "muş": "muş", "muşum": "muşum", "muşsun": "muşsun", "muşlar": "muşlar"}
_SORU = {"um": "muyum", "sun": "musun", "uz": "muyuz", "sunuz": "musunuz"}
_TOKEN = re.compile(r"(\W*)([^\W\d_]+)(\W*)")
_UP = str.maketrans("iı", "İI")
_PREFIX = {"gorku": "korku", "gorhı": "korku", "gorkmı": "korkmu",
           "gorhu": "korku", "bahı": "bakı", "yiyi": "yi", "geti": "getiri"}


def _surface(word, replacement):
    lead, token, tail = _TOKEN.fullmatch(word).groups()
    if token.isupper():
        replacement = replacement.translate(_UP).upper()
    elif token.istitle():
        replacement = replacement[0].translate(_UP).upper() + replacement[1:]
    return lead + replacement + tail


def _verb(x):
    match = re.fullmatch(r"(.+[ıiuü])yo(.*)", x)
    if match and match[2] in _EK:
        base = _PREFIX.get(match[1], match[1]) + "yor"
        return base, _EK[match[2]], "Prog1"
    match = re.fullmatch(r"(.+?)[ei]?ce(m|z)", x)
    if match:
        return match[1] + ("eceğim" if match[2] == "m" else "eceğiz"), "", "Fut"
    match = re.fullmatch(r"(.+?)[aı]?ca(m|z)", x)
    if match:
        return match[1] + ("acağım" if match[2] == "m" else "acağız"), "", "Fut"


def candidates(words, tags):
    """Her aday (konum, yeni sözcükler, tür, doğrulanacak çekim). Aralıklar ayrık."""
    if not words or len(words) != len(tags):
        raise ValueError("Sözcük ve biçimbilim sayısı uyuşmuyor.")
    keys = list(map(_lower, words))
    skip = -1
    for i, (word, x, tag) in enumerate(zip(words, keys, tags)):
        if i == skip or not _TOKEN.fullmatch(word):
            continue
        after = keys[i + 1] if i + 1 < len(words) else ""
        if tag.startswith("Unknown|1|") and (form := _verb(x)):
            base, ending, tense = form
            if (ending in _SORU and after in {"mı", "mi", "mu", "mü"}
                    and _TOKEN.fullmatch(words[i+1]) and word[-1].isalpha()):
                skip = i + 1
                yield i, [_surface(word, base), _surface(words[i+1], _SORU[ending])], "Soru ve kişi eki", tense
            else:
                yield i, [_surface(word, base + ending)], "Konuşma dili", tense


def _replace(words, edits):
    copy = words.copy()
    for i, new, *_ in edits:
        copy[i:i+len(new)] = new
    return copy


def _valid(edit, tags):
    start, new, _, tense = edit
    parsed = [_Tag.parse(t) for t in tags[start:start+len(new)]]
    if any(t.count != 1 or t.pos in {"Punct", "Unknown"} or t.secondary == "ProperNoun" for t in parsed):
        return False
    return not tense or (parsed[0].pos == "Verb" and tense in parsed[0].morph
                         and (len(new) == 1 or parsed[1].pos == "Question"))


def normalize(words, analyze):
    """Aday düzenlemeyi ancak yeni çözüm beklenen çekimi içerirse kabul et."""
    tags = analyze(words)
    edits = list(candidates(words, tags))
    while edits:
        changed = _replace(words, edits)
        checked = analyze(changed)
        if len(checked) != len(words):
            raise ValueError("Düzeltilmiş sözcüklerle biçimbilim sayısı uyuşmuyor.")
        kept = [edit for edit in edits if _valid(edit, checked)]
        if kept == edits:
            return changed, checked
        edits = kept
    return words.copy(), tags
