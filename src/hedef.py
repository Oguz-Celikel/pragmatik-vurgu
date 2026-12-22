"""Onaylı BIO hedefleri ve isteğe bağlı unvan / edat kayıpları."""
import math
from bio import to_spans


def _check_labels(tags, size):
    if (not isinstance(tags, list) or len(tags) != size
            or any(type(t) is not int or t not in (0, 1, 2) for t in tags)):
        raise ValueError("Her sözcük için bir BIO etiketi gerekli.")
    to_spans(tags)  # Öbek başında veya O etiketinden sonra I gelemez.


def checked_spans(spans, size):
    if not isinstance(spans, list) or not spans:
        raise ValueError("Unvan aralıkları boş olamaz.")
    out = []
    for s in spans:
        if (not isinstance(s, (tuple, list)) or len(s) != 2 or any(type(k) is not int for k in s)
                or not (out[-1][1] if out else 0) <= s[0] < s[1] <= size or s[1]-s[0] < 2):
            raise ValueError("Unvan öbeği sınırları geçersiz.")
        out.append(tuple(s))
    return out


TITLE_WEIGHT = 0.10  # Deney başlangıç değeri. Kontrol koşulunda 0 kullanılır.
POSTPOSITION_WEIGHT = 0.10  # Edat öbeği için ayrı deney katsayısı. 0 ek terimi kapatır.


def check_row(row):
    if row.get("annotation_status") != "approved":
        raise ValueError("Yalnız insan onaylı BIO hedefleri kullanılabilir.")
    y = row["label_ids"]
    _check_labels(y, row["length"])
    if 1 not in y:
        raise ValueError("Onaylı cümlede en az bir öbek gerekli.")
    return y


def _require_training(rows):
    if not rows or any(r["partition"] not in ("train", "extra") for r in rows):
        raise ValueError("Eğitim grubu yalnız train ve extra kayıtlarından oluşmalı.")
    return [check_row(r) for r in rows]


def training_targets(rows, *, device=None):
    """Soru ve alt parçalar çıkarıldıktan sonraki sözcük hedefleri ve maskesi [B,W]."""
    import torch
    ids = _require_training(rows)
    lengths = torch.tensor([len(y) for y in ids], device=device)
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(y, dtype=torch.long, device=device) for y in ids], batch_first=True)
    mask = torch.arange(labels.size(1), device=device)[None, :] < lengths[:, None]
    return labels, mask


def approved_titles(row):
    """Yalnız sınırları insanın onayladığı öbekle birebir örtüşen adaylar."""
    gold = {tuple(s) for s in to_spans(check_row(row))}
    groups = row.get("title_spans", [])
    return gold.intersection(checked_spans(groups, row["length"])) if groups else set()


def approved_postpositions(row):
    """Edat adayıyla aynı başlangıç ve bitişe sahip insan onaylı öbekler."""
    gold = {tuple(s) for s in to_spans(check_row(row))}
    groups = row.get("postposition_spans", [])
    if groups == []:
        return set()
    try:
        return gold.intersection(checked_spans(groups, row["length"]))
    except ValueError as exc:
        raise ValueError("Edat öbeği sınırları geçersiz.") from exc


def _span_scores(rows, predictions, approved, *, count_final_only=False):
    exact = split = partial = missed = final_only = 0
    for row in rows:
        guess = predictions[row["id"]]
        _check_labels(guess, row["length"])
        spans = to_spans(guess)
        for a, b in approved(row):
            hits = [(i,j) for i,j in spans if i < b and a < j]
            if (a,b) in hits:
                exact += 1
            elif not hits:
                missed += 1
            elif len(hits) > 1:
                split += 1
            else:
                partial += 1
                final_only += int(hits == [(b-1, b)])
    total = exact + partial + split + missed
    scores = dict(total=total, exact=exact, split=split, partial=partial, missed=missed,
                  recall=exact/total if total else None)
    if count_final_only:
        scores["postposition_only"] = final_only
    return scores


def title_scores(rows, predictions):
    """Tam eşleşme, bölünme, diğer sınır hataları ve atlama. Birim onaylı unvan öbeği."""
    return _span_scores(rows, predictions, approved_titles)


def postposition_scores(rows, predictions):
    """Yalnız edatın seçildiği örnekler (postposition_only), partial sayısının alt kümesidir."""
    return _span_scores(rows, predictions, approved_postpositions, count_final_only=True)


def supervised_loss(scores, rows, *, crf=None, title_weight=TITLE_WEIGHT,
                    postposition_weight=POSTPOSITION_WEIGHT):
    """[B,W,3] BIO puanları. Tam onaylı unvan ve edat öbekleri için ayrı yardımcı CE."""
    from torch.nn.functional import cross_entropy
    if not math.isfinite(title_weight) or title_weight < 0:
        raise ValueError("Unvan kayıp katsayısı sonlu ve negatif olmayan bir sayı olmalı.")
    if not math.isfinite(postposition_weight) or postposition_weight < 0:
        raise ValueError("Edat kayıp katsayısı sonlu ve negatif olmayan bir sayı olmalı.")
    y, mask = training_targets(rows, device=scores.device)
    if scores.shape != (*y.shape, 3):
        raise ValueError("Puanlar yalnız yanıt sözcükleriyle hizalı olmalı.")
    if crf is not None:
        if not crf.batch_first:
            raise ValueError("CRF için batch_first=True gerekli.")
        base = -crf(scores, y, mask=mask, reduction="token_mean")
    else:
        base = cross_entropy(scores[mask], y[mask])
    # İki küme de aynı onaylı BIO öbeklerinin alt kümesi. Çakışma ancak
    # birebir eşleşmeyle mümkündür. Aynı öbeğe yalnız ilk etkin terimi uygula.
    used = set()
    for weight, field, approved in (
            (title_weight, "title_spans", approved_titles),
            (postposition_weight, "postposition_spans", approved_postpositions)):
        if not weight:
            continue
        selected = {(i, a, b) for i, row in enumerate(rows) if field in row
                    for a, b in approved(row)} - used
        if not selected:
            continue
        used.update(selected)
        group_mask = mask.new_zeros(mask.shape)
        for i, a, b in selected:
            group_mask[i, a:b] = True
        base = base + weight * cross_entropy(scores[group_mask], y[group_mask])
    return base
