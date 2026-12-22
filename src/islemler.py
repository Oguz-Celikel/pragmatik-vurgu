"""Etiketleme için mini yığınlar, gerçek sözcükler üzerindeki kayıp ve puanlama."""
import math
import random

import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence

from bio import to_spans
from hedef import title_scores, postposition_scores

BS = 32


def batches(rows, seed=None):
    """Benzer uzunlukları topla. Sadece eğitimde eşit uzunlukları ve yığınları karıştır."""
    indices = list(range(len(rows)))
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(indices)
    indices.sort(key=lambda i: rows[i]["length"])
    parts = [indices[j:j + BS] for j in range(0, len(rows), BS)]
    if seed is not None:
        rng.shuffle(parts)
    return parts


def inputs(rows, matrix, normalize=True):
    """Sözcük vektörleri ile etiketleri ayrı dizilerde tut."""
    key = "start" if normalize else "raw_start"
    x = [matrix[r[key]:r[key] + r["length"]] for r in rows]
    y = [torch.tensor(r["label_ids"], dtype=torch.long) for r in rows]
    if any(len(t) != len(v) for t, v in zip(y, x, strict=True)):
        raise ValueError("Etiket ve vektör sayısı farklı.")
    return x, y


def tensors(arrays, ids):
    """Sağ dolgu ile X [N,W,D], Y [N,W] ve gerçek sözcük maskesi [N,W] döndür."""
    x, y = arrays
    xx = pad_sequence([x[i] for i in ids], batch_first=True)
    yy = pad_sequence([y[i] for i in ids], batch_first=True, padding_value=-1)
    mask = yy.ge(0)
    return xx, yy.clamp_min(0), mask


def base_loss(net, e, y, mask):
    if net.crf is None:
        return cross_entropy(e[mask], y[mask])
    return -net.crf(e, y, mask=mask, reduction="token_mean")


def spans(y):
    return set(map(tuple, to_spans(y)))


def div(x, y):
    return x / y if y else 0.0


def scores(rows, preds):
    """Öbek düzeyinde tam eşleşme. Hata matrisi satırlarında referans, sütunlarda tahmin var."""
    tp = fp = fn = correct = multi = all_multi = second = empty = extra = 0
    counts = [[0] * 3 for _ in range(3)]
    for row in rows:
        pred = preds[row["id"]]
        gold, guess = spans(row["label_ids"]), spans(pred)
        tp += len(gold & guess)
        fp += len(guess - gold)
        fn += len(gold - guess)
        correct += int(gold == guess)
        empty += int(not guess)
        if len(gold) > 1:
            multi += 1
            all_multi += int(gold == guess)
            second += int(sorted(gold)[1] in guess)
            extra += max(0, len(guess) - len(gold))
        for ref, tag in zip(row["label_ids"], pred, strict=True):
            counts[ref][tag] += 1
    return dict(
        n=len(rows), tp=tp, fp=fp, fn=fn, precision=div(tp, tp + fp), recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn), confusion=counts, exact=div(correct, len(rows)),
        empty=empty, B_recall=div(counts[1][1], sum(counts[1])),
        I_recall=div(counts[2][2], sum(counts[2])), multiple=multi,
        second_recall=div(second, multi), all_multi=div(all_multi, multi),
        extra_multi=div(extra, multi), titles=title_scores(rows, preds),
        edat=postposition_scores(rows, preds),
    )


@torch.no_grad()
def evaluate(net, rows, arrays):
    net.eval()
    predictions = {}
    total = n = 0
    for ids in batches(rows):
        x, y, mask = tensors(arrays, ids)
        e, _ = net(x, mask)
        count = int(mask.sum())
        total += count * base_loss(net, e, y, mask).item()
        n += count
        for i, guess in zip(ids, net.decode(e, mask), strict=True):
            predictions[rows[i]["id"]] = guess
    if not math.isfinite(total):
        raise ValueError("Geçersiz doğrulama kaybı.")
    return dict(scores(rows, predictions), loss=total / n), predictions


def aux_focal(e, y, m):
    """Çok sözcüklü vurgularda B ve I için ağırlık 3, diğer konumlar için 1. Gama 2."""
    next_i = torch.zeros_like(m)
    next_i[:, :-1] = (y[:, 1:] == 2) & m[:, 1:]
    focus = ((y == 1) & next_i) | (y == 2)
    weights = 1 + 2 * focus[m].float()
    ce = cross_entropy(e[m], y[m], reduction="none")
    return (weights * (1 - torch.exp(-ce)).square() * ce).sum() / weights.sum()


def reduce_lr(optimizer):
    for group in optimizer.param_groups:
        group["lr"] = max(0.0000625, group["lr"] * 0.5)
