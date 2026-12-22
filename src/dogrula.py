"""Anonim BIO dizilerinden makaledeki ana sonuçları yeniden hesaplar.

Standart kullanımda model, internet, NumPy veya PyTorch gerekmez.
--bootstrap ile NumPy kullanarak eşleştirilmiş güven aralıklarını da sınar.
Bu denetim kayıtlı tahminleri puanlar. Eğitim veya yeni model çıkarımı yapmaz.
"""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from bio import to_spans

ROOT = Path(__file__).resolve().parents[1] / "sonuclar"
SEEDS = (42, 43, 44)
ENCODERS = ("berturk", "bilge")
MODELS = [f"{e}_H{h}" for e, h in product(ENCODERS, range(9))]
COUNTS = {"dev": 324, "test": 354, "okur": 120, "tweet": 100, "yorum": 100}
REPEATS, BOOT_SEED = 10_000, 42


def table(name, *columns):
    """Özet tablolarında aynı anahtarlı iki satıra izin verme."""
    rows = {}
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[c] for c in columns)
            if key in rows:
                raise ValueError(f"{name} içinde yinelenen anahtar {key}")
            rows[key] = row
    return rows


def compare(key, expected, actual, tol=1e-10):
    if not isclose(float(expected), actual, rel_tol=0, abs_tol=tol):
        raise ValueError(f"{key} için kayıtlı değer {expected}, hesaplanan {actual}.")


def spans(tags):
    return set(map(tuple, to_spans(["OBI".index(t) for t in tags])))


def boundaries(counts, gold, pred):
    """Her referans vurguya tek karar ver. Geç başlangıç, yalnız bitişin alt kümesidir."""
    for a, b in gold:
        if (a, b) in pred:
            counts[f"hit{min(3, b - a)}"] += 1
        if b - a == 1:
            continue
        if (a, b) in pred:
            counts["both"] += 1
        elif any(j == b for _, j in pred):
            counts["end_only"] += 1
            counts["late_start"] += any(i > a and j == b for i, j in pred)
        elif any(i == a for i, _ in pred):
            counts["start_only"] += 1
        else:
            counts["neither"] += 1


def read_predictions():
    # Bir satır bir cümle. Özgün grupların sözlük sırası tamsayılarla korunur.
    runs = list(product(MODELS, SEEDS))
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    limits = defaultdict(Counter)
    samples, owners = Counter(), {}
    with gzip.open(ROOT / "tahminler.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = ["part", "group", "row", "gold"] + [f"{m}_{s}" for m, s in runs]
        if next(reader) != header:
            raise ValueError("Tahmin sütunları 54 ana koşuyla eşleşmiyor.")
        for part, number, index, target, *predictions in reader:
            group = int(number)
            samples[part] += 1
            if part not in COUNTS or int(index) != samples[part] or owners.setdefault(group, part) != part:
                raise ValueError(f"Geçersiz sıra veya çakışan grup {part} / {number} / {index}")
            gold = spans(target)
            if not gold:
                raise ValueError(f"Boş referans {part} / {index}")
            for (model, seed), tags in zip(runs, predictions, strict=True):
                if len(tags) != len(target):
                    raise ValueError(f"Etiket uzunluğu farklı {part} / {index} / {model} / {seed}")
                pred = spans(tags)
                hit = len(gold & pred)
                counts = groups[part, model, seed][group]
                counts[0] += hit
                counts[1] += len(pred) - hit
                counts[2] += len(gold) - hit
                if part == "okur" and model.endswith("_H3"):
                    boundaries(limits[model.split("_")[0], str(seed)], gold, pred)
    if samples != COUNTS:
        raise ValueError(f"Beklenmeyen cümle sayıları {samples}")
    # OOD için iki alt kümenin grup sayımları birleşir. F1 oranlarını ortalamayız.
    for model, seed in runs:
        groups["ood", model, seed] = groups["tweet", model, seed] | groups["yorum", model, seed]
    samples["ood"] = samples["tweet"] + samples["yorum"]
    return groups, samples, limits


def check_scores(groups, samples, limits):
    runs = table("ana-kosular.csv", "encoder", "head", "seed", "part")
    means = table("ana-ortalama.csv", "encoder", "head", "part")
    bounds = table("sinir.csv", "encoder", "seed")
    compare("Koşu sayısı", 324, len(runs))
    compare("Ortalama sayısı", 108, len(means))
    compare("Sınır sayımı", 6, len(bounds))
    for key, reference in bounds.items():
        for field in ("both", "end_only", "start_only", "neither", "late_start", "hit1", "hit2", "hit3"):
            compare((key, field), reference[field], limits[key][field])

    print("H3 tam eşleşme mikro F1 (%)     BERTurk     Bilge")
    for part in samples:
        h3 = []
        for model in MODELS:
            encoder, head = model.split("_")
            reference = means[encoder, head, part]
            compare((part, model, "n"), reference["n"], samples[part])
            values = []
            for seed in SEEDS:
                key = encoder, head, str(seed), part
                row = runs[key]
                by_group = groups[part, model, seed]
                tp, fp, fn = map(sum, zip(*by_group.values()))
                f1 = 2 * tp / (2 * tp + fp + fn)
                for field, score in (("tp", tp), ("fp", fp), ("fn", fn), ("f1", f1),
                                     ("sentences", samples[part]), ("groups", len(by_group))):
                    compare((key, field), row[field], score)
                compare(key, reference[f"f1_{seed}"], 100 * f1, 1e-6)
                values.append(100 * f1)
            compare((model, part, "F1"), reference["f1_pct"], mean(values), 1e-6)
            compare((model, part, "SS"), reference["f1_sd_pp"], stdev(values), 1e-6)
            if head == "H3":
                h3.append(mean(values))
        print(f"{part:<30}{h3[0]:9.2f}{h3[1]:11.2f}".replace(".", ","))
    print("324 koşu-küme sonucu, 108 ortalama ve 6 sınır sayımı doğrulandı.")


def check_intervals(groups, parts):
    """Aynı grup ağırlıklarını her iki modele ve her üç tohuma uygula."""
    import numpy as np

    def effect(counts):
        tp, fp, fn = np.moveaxis(counts, -1, 0)
        f1 = 2 * tp / (2 * tp + fp + fn)
        return 100 * (f1[..., 0] - f1[..., 1])

    refs = table("farklar.csv", "part", "left", "right")
    checked = 0
    for part in parts:
        ids = sorted(groups[part, "berturk_H3", 42])
        n = len(ids)
        rng = np.random.default_rng(BOOT_SEED)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)
        for (dataset, left, right), ref in refs.items():
            if dataset != part:
                continue
            # [grup, tohum, model, TP/FP/FN]
            data = np.array([[[groups[part, model, seed][g] for model in (left, right)]
                              for seed in SEEDS] for g in ids])
            point = effect(data.sum(axis=0)).mean()
            samples = (weights @ data.reshape(n, -1)).reshape(REPEATS, *data.shape[1:])
            lo, hi = np.quantile(effect(samples).mean(axis=1), [.025, .975])
            for key, value in (("groups", n), ("repeats", REPEATS), ("delta_pp", point),
                               ("lo95_pp", lo), ("hi95_pp", hi)):
                compare((part, left, right, key), ref[key], value)
            checked += 1
            if (left, right) == ("berturk_H3", "bilge_H3"):
                print(f"{part:<8} H3 farkı {point:+.2f} puan, %95 GA [{lo:+.2f}, {hi:+.2f}]".replace(".", ","))
    compare("Ana karşılaştırma sayısı", 54, checked)
    print("54 eşleştirilmiş güven aralığı doğrulandı. Çapraz doğrulama ayrı bir deneydir.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="NumPy ile 10.000 eşleştirilmiş çekiliş")
    args = parser.parse_args()
    groups, samples, limits = read_predictions()
    check_scores(groups, samples, limits)
    if args.bootstrap:
        check_intervals(groups, samples)


if __name__ == "__main__":
    main()
