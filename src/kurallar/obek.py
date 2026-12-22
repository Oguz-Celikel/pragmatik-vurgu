"""Bağımsız yargıyı ve yerel öbekleri belirle. Sözcüklerle biçimbilim tek girdidir.

Birleşik ve belirsiz yapılardaki çözüm özellikle insan incelemesine yönlendirilir.
Seçimler eğitim etiketi veya doğrulanmış dilbilgisi çözümlemesi değildir.
"""
import re
from .kural import suggest as single, _Tag, _lower, _WH, _start
from .aralik import to_bio
ADD = {'de', 'da', 'dahi', 'bile', 'ki'}
CONJ = {'ve', 'veya', 'ama', 'fakat', 'ancak', 'sonra', 'hem', 'lakin', 'üstelik', 'oysa', 'çünkü', 'yine', 'derken'}
TIME = {'sabah', 'akşam', 'öğle', 'akşamı', 'sabahı', 'gece', 'gecesi', 'günü', 'öğleden', 'önce', 'sonra', 'yıl', 'hafta', 'gün', 'zaman'}
WHEN = {'pazartesi', 'salı', 'çarşamba', 'perşembe', 'cuma', 'cumartesi', 'pazar', 'dün', 'yarın', 'bugün', 'önceki', 'geçen', 'bu', 'her', 'o'}
AUX = {'yardım', 'teşekkür', 'devam', 'hareket', 'kabul', 'redd', 'itiraz', 'dans', 'takip', 'dikkat', 'merak', 'fark', 'davet', 'seyahat', 'ziyaret', 'terk', 'tercih', 'tekrar', 'seyir', 'ilan', 'hizmet', 'aff', 'sohbet', 'rahatsız', 'tahmin', 'kayb', 'işaret', 'idare', 'nefret', 'mutlu', 'razı', 'söz', 'hak', 'hayal', 'şikâyet', 'şikayet'}
FROZEN = {'nedense', 'neyse', 'yoksa', 'meğerse', 'nasılsa', 'oysa', 'öyleyse', 'halbuki', 'herkes', 'kimse', 'ise', 'herhalde'}
POSSESS = {'P1sg', 'P2sg', 'P1pl', 'P2pl'}


def nominal(s):
    return bool(re.fullmatch('(?:var|yok)(?:mış|muş|dı|du|tı|tu|sa|se|dır|tur|tır|lar|muşlar|mışlar)?', s))


def qparticle(s, t):
    return t.pos == 'Question' or bool(re.fullmatch('m[ıiuü](?:(?:y(?:d[ıiuü]|m[ıiuü]ş|s[ae])|s[ıiuü]n|y[ıiuü][mz])(?:[mnk]|[ıiuü]z|[ıiuü]n[ıiuü]z|l[ae]r)?)?', s))


def verbal(a):
    return a.pos == 'Verb' and (not (a.root == 'Verb' and 'Zero' in a.morph and ('Inf2' in a.morph)))


def conditional(a):
    return a.pos == 'Verb' and bool(a.morph & {'Cond', 'Desr'})


def compound(prev, verb):
    return prev in AUX and re.fullmatch('(?:ed|et|eyle|ol)\\w*', verb) or (prev in {'karar', 'cevap', 'söz', 'yanıt', 'haber', 'izin', 'ses', 'can', 'akıl', 'emek', 'zarar', 'hak'} and verb.startswith('ver')) or (prev in {'yola', 'ortaya'} and verb.startswith('çık')) or (prev in {'göz', 'bir', 'adım'} and verb in {'attı', 'atmış', 'attılar'})


def clipwords(words, tags):
    return [i for i, (s, t) in enumerate(zip(words, tags, strict=True)) if t.pos != 'Punct' and any((c.isalnum() for c in s))]


def clauses(words, tags):
    """İki bağımsız yüklem ve yargı sınırı arar. Özne veya nesne listesi tek kalır."""
    w = list(map(_lower, words))
    cuts = []
    lo = 0
    for i in range(len(w) - 1):
        if not re.search('[,;.!?…:][”"’»]*$', words[i]) and w[i + 1] not in {'ve', 'ama', 'fakat', 'lakin', 'ancak'}:
            continue
        left = [j for j in range(lo, i + 1) if verbal(tags[j])]
        right = [j for j in range(i + 1, len(w)) if verbal(tags[j])]
        if not left or not right or conditional(tags[left[-1]]) or (w[left[-1]] in {'ise', 'değil'}):
            continue
        if w[i + 1] in {'ki', 'diye', 'de', 'da', 'dedi', 'demiş', 'diyerek'} or w[i] in ADD:
            continue
        if left[-1] != i and (not re.search('[.!?;]', words[i])):
            continue
        at = i + 1
        while at < len(w) and w[at] in CONJ:
            at += 1
        if at >= right[-1] and (not re.search('[.!?;]', words[i])):
            continue
        if not clipwords(words[lo:i + 1], tags[lo:i + 1]) or not clipwords(words[at:], tags[at:]):
            continue
        cuts.append((lo, i + 1))
        lo = at
    return cuts + [(lo, len(w))]


def local(words, raw):
    strict = single(words, raw)
    ts = list(map(_Tag.parse, raw))
    ix = clipwords(words, ts)
    if not ix:
        raise ValueError('Sözcük konumu yok')
    ws = [words[i] for i in ix]
    w = list(map(_lower, ws))
    t = [ts[i] for i in ix]
    n = len(ix)
    finite = [i for i, a in enumerate(t) if verbal(a) and w[i] not in FROZEN]
    pred = finite[-1] if finite else n - 1
    neg = [j for j, s in enumerate(w) if s == 'değil']
    ques = [i for i in range(n) if qparticle(w[i], t[i])]
    wh = [i for i in range(n) if w[i] in _WH or t[i].secondary == 'QuestionPron']
    cond = [i for i in finite if conditional(t[i])]
    links = [i for i in range(1, n) if w[i] in ADD and (t[i].pos == 'Conjunction' or w[i] in {'bile', 'dahi'})]

    def emit(lo, hi, rule, reason, review=True):
        a, b = (ix[lo], ix[hi] + 1)
        if any((z.pos == 'Punct' for z in ts[a:b])):
            a = b - 1
        return dict(predicate=ix[pred], rule=rule, reason=reason, review=review, label_ids=to_bio([(a, b)], len(words)))

    def group(end, rule, reason):
        e = end
        while e > 0 and (w[e] in ADD | {'ise', 'ya', 'ama', 'sadece', 'yalnızca'} or t[e].pos == 'Conjunction'):
            e -= 1
        maybe = {i for i in range(e) if t[i].root == 'Adjective' and ws[i].istitle() and (not i)}
        a = _start(e, t, w, maybe)
        if a is None:
            a = e
        if e and w[e] in TIME and (w[e - 1] in WHEN):
            a = min(a, e - 1)
        if e and w[e] in {'kadar', 'gibi', 'bir'} and (w[e - 1] in {'bu', 'o', 'şu', 'öyle', 'şöyle', 'böyle', 'ne'}):
            a = min(a, e - 1)
        if e and w[e] in {'sonra', 'önce'} and (t[e - 1].pos == 'Noun'):
            a = min(a, e - 1)
        if e and w[e] in {'çok', 'az', 'fazla', 'iyi', 'güzel', 'zor', 'hızlı'} and (w[e - 1] in {'en', 'daha', 'pek', 'çok'}):
            a = min(a, e - 1)
        if e and w[e] == w[e - 1]:
            a = min(a, e - 1)
        if e and 'Gen' in t[e - 1].morph and (t[e].pos == 'Noun'):
            a = min(a, e - 1)
        # Bir bağlaç veya virgülün ötesine taşma.
        for k in range(a, e):
            if re.search('[,;:!?]', ws[k]) or t[k].pos == 'Conjunction':
                a = k + 1
        return emit(a, e, rule, reason)
    if n >= 2 and w[-1] in {'mış', 'miş', 'muş', 'müş', 'idi', 'imiş', 'dır', 'dir'}:
        pred = n - 2
        return emit(pred, pred, 'fallback', 'Ek fiil ayrı yazılmış olabilir. Ana sözcüğü ve kaynak metni kontrol et.')
    if strict['rule'] == 'conditional' and any((s in FROZEN and strict['label_ids'][ix[j]] for j, s in enumerate(w))):
        strict['label_ids'] = []
    if strict['label_ids'] and w[0] in {'ama', 'ancak', 've', 'hem', 'fakat', 'ki', 'de', 'da', 'çünkü', 'bile'} and strict['label_ids'][ix[0]]:
        return emit(pred, pred, 'fallback', 'İlk sözcük bağlaç olabilir. Yüklemi ve önceki yargıyı doğrula.')
    if strict['label_ids'] and n >= 2 and (strict['label_ids'][ix[1]] == 1) and (t[0].pos == 'Adjective') and (t[1].pos == 'Noun') and (t[1].morph & POSSESS) and (ix[1] == ix[0] + 1):
        strict['label_ids'][ix[0]] = 1
        strict['label_ids'][ix[1]] = 2
        strict.update(review=True, reason='İyelikli adla birlikte baştaki sıfat da seçildi. Öbek sınırını kontrol et.')
    if cond and cond[0] < pred and ('?' not in ''.join(words)) and wh and (wh[0] < cond[0]):
        return emit(cond[0], cond[0], 'conditional', 'Soru işareti olmayan koşullu anlatım. Soru sözcüğünü ve yan cümleyi kontrol et.')
    if ques and 0 < ques[0] < n - 1 and (w[ques[0] - 1] == w[ques[0] + 1]):
        j = ques[0]
        return emit(j - 1, j + 1, 'particle', 'Soru ekli pekiştirme olabilir. Tekrar edilen öbeği kontrol et.')
    # Güçlü işaretleri olan yalın cümlelerde ilk çözümü koru.
    if strict['label_ids'] and strict['rule'] in {'conditional', 'wh', 'question_particle', 'de_da', 'ki'} and ('yoksa' not in w):
        if strict['rule'] == 'de_da' and any((w[j - 1] in {'daha', 'ya', 've', 'bir'} for j in links)):
            strict['review'] = True
        return strict
    if ques and ques[0] > 0:
        return group(ques[0] - 1, 'question_particle', 'Soru ekinden önceki öge aday. Diğer odak ipuçlarını kontrol et.')
    if wh and ('?' in ' '.join(words) or any((t[k].secondary == 'QuestionPron' for k in wh))):
        j = wh[0]
        plus = j + 1 < n and (w[j] == 'ne' and w[j + 1] in {'zaman', 'kadar', 'için'} or w[j] in {'kaç', 'hangi', 'kaçıncı'})
        return emit(j, j + int(plus), 'wh', 'Soru sözcüğü veya soru öbeği aday. Soru işlevini denetle.')
    if cond and cond[0] < n - 1 and (cond[0] != pred):
        j = cond[0]
        return emit(j, j, 'conditional', 'Koşul çekimi aday. Birden fazla yargının ilişkisini denetle.')
    if links:
        k = next((i for i in links if w[i - 1] not in {'ya', 'hem', 've', 'bir', 'daha'}), None)
        if k is not None:
            return group(k - 1, 'particle', 'Ayrı yazılan “' + w[k] + '” öncesindeki öge aday. Bağlacın işlevini kontrol et.')
    if neg and neg[-1] < pred - 1 and (len(finite) > 1):
        return group(pred - 1, 'local', '“Değil” ile yapılan düzeltmede son yüklem öncesi aday. Karşıtlığı denetle.')
    if neg and neg[-1] == n - 1 and pred:
        return group(pred - 1, 'local', 'Olumsuz isim yükleminde “değil” öncesindeki öge aday.')
    if nominal(w[-1]) and (not finite or pred == n - 1):
        return emit(n - 1, n - 1, 'nominal', 'Varlık veya yokluk bildiren yüklem seçildi.', not bool(strict['label_ids']) or len(finite) > 1)
    if pred and compound(w[pred - 1], w[pred]):
        if pred == 1:
            return emit(0, 1, 'initial', 'Cümle başında olası birleşik yüklem. Sınırlarını kontrol et.')
        return group(pred - 2, 'local', 'Birleşik yüklemden önceki öge aday. Birleşik eylemi kontrol et.')
    if strict['label_ids'] and 'yoksa' not in w and (not (pred >= 2 and (w[pred - 1] in TIME or w[pred - 2] == w[pred - 1] or w[pred - 2] in {'en', 'daha', 'pek', 'çok'}))):
        return strict
    if not finite or t[pred].root != 'Verb':
        if not finite and (n == 1 or t[pred].pos in {'Unknown', 'Conjunction', 'PostPositive', 'Determiner'} or t[pred].root == 'Verb'):
            return emit(pred, pred, 'fallback', 'Yüklem net değil. Son söz yaklaşık aday, cümle sınırını ve yüklemi kontrol et.')
        return emit(pred, pred, 'nominal', 'Olası isim yükleminin ana sözcüğü. Eksiltili anlatım olup olmadığını kontrol et.')
    if pred == 0:
        return emit(0, 0, 'initial', 'Yüklem başta görünüyor. Sözcüğün görevini ve devrik yapıyı kontrol et.')
    if pred >= 2 and w[pred - 1] in {'diye', 'diyerek'} and (len(finite) >= 2):
        return group(max(0, finite[-2] - 1), 'local', 'Aktarılan sözün yüklemi öncesindeki öge aday. Konuşma sınırını gözden geçir.')
    if len(finite) > 1:
        return group(pred - 1, 'local', 'Birden fazla olası yüklem var. Son yargının öncesi aday, diğer vurguları kontrol et.')
    return group(pred - 1, 'local', 'Yükleme yakın öge aday. Sınırları ve varsa yan cümleyi kontrol et.')


def suggest(words, tags):
    if len(words) != len(tags) or not words:
        raise ValueError('Sözcük ve çözüm dizileri eksik.')
    t = list(map(_Tag.parse, tags))
    ranges = clauses(words, t)
    if len(ranges) == 1:
        return local(words, tags)
    labels = [0] * len(words)
    predicates = []
    for start, end in ranges:
        item = local(words[start:end], tags[start:end])
        labels[start:end] = item['label_ids']
        if item.get('predicate') is not None:
            predicates.append(start + item['predicate'])
    return dict(label_ids=labels, predicate=predicates[-1] if predicates else None, review=True, rule='clause', reason=f'{len(ranges)} yargı için ayrı öbek önerildi. Yargı sayısını ve öbek sınırlarını kontrol et.')
