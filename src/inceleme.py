"""Yayımlanan anonim kayıtları ve 54 koşunun tahminlerini salt okunur incele."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from zlib import error as CompressionError

from bio import to_spans
from dogrula import COUNTS, ENCODERS, MODELS, SEEDS, spans
from hedef import check_row


ROOT = Path(__file__).resolve().parents[1]
SIZES = {"train": 8015, "dev": 324, "test": 354, "ood": 200, "okur": 120}
VECTOR_ROWS = 76_205  # 19 Aralık deneyindeki özgün ve normalleştirilmiş gösterimler.
COLUMNS = [f"{model}_{seed}" for model in MODELS for seed in SEEDS]
HEADS = {model.rsplit("_", 1)[1] for model in MODELS}


def _read_rows():
    with gzip.open(ROOT / "deney" / "veri.json.gz", "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, dict) or rows.keys() != SIZES.keys():
        raise ValueError("Veri bölümleri deney kaydıyla uyuşmuyor.")
    ids, groups = set(), {}
    for part, items in rows.items():
        if not isinstance(items, list) or len(items) != SIZES[part]:
            raise ValueError(f"{part} bölümünde {SIZES[part]} kayıt bekleniyor.")
        for i, item in enumerate(items, 1):
            if (not isinstance(item, dict) or item.get("partition") != part
                    or any(not isinstance(item.get(k), str) or not item[k].strip()
                           for k in ("id", "group", "source"))
                    or item["id"] in ids or groups.setdefault(item["group"], part) != part
                    or item.get("approval_mode") not in ("individual", "bulk")):
                raise ValueError(f"{part} bölümündeki {i}. kaydın kimliği, grubu veya onayı geçersiz.")
            ids.add(item["id"])
            size = item.get("length")
            if (type(size) is not int or size <= 0
                    or any(type(item.get(k)) is not int or not 0 <= item[k] <= VECTOR_ROWS - size
                           for k in ("start", "raw_start"))):
                raise ValueError(f"{item['id']} için sözcük konumları geçersiz.")
            try:
                check_row(item)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{item['id']} için referans BIO dizisi geçersiz.") from exc
    return rows


def _read_predictions(rows):
    # OOD satırları iç içe. Tahminlerde her kaynağın sırası ayrı ayrı 1'den başlar.
    parts = {k: rows[k] for k in ("dev", "test", "okur")}
    for part, source in (("tweet", "Tweet"), ("yorum", "Ürün yorumu")):
        parts[part] = [r for r in rows["ood"] if r["source"] == source]
    if {k: len(v) for k, v in parts.items()} != COUNTS:
        raise ValueError("Tahmin bölümleri ile veri kaynakları eşleşmiyor.")
    groups = sorted({r["group"] for items in parts.values() for r in items})
    group_numbers = {name: str(i) for i, name in enumerate(groups, 1)}
    predictions, counts = {}, Counter()
    with gzip.open(ROOT / "sonuclar" / "tahminler.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["part", "group", "row", "gold", *COLUMNS]:
            raise ValueError("Tahmin başlıkları 54 koşuyla eşleşmiyor.")
        for fields in reader:
            if len(fields) != 4 + len(COLUMNS):
                raise ValueError(f"Tahmin dosyasında {reader.line_num}. satır eksik veya hatalı.")
            part, group, index, gold, *tags = fields
            counts[part] += 1
            if part not in parts or counts[part] > COUNTS[part] or index != str(counts[part]):
                raise ValueError(f"Tahmin satırının bölümü veya sırası geçersiz ({part}, {index}).")
            row = parts[part][counts[part] - 1]
            if (group_numbers[row["group"]] != group
                    or gold != "".join("OBI"[v] for v in row["label_ids"])):
                raise ValueError(f"{row['id']} için grup veya referans etiketi uyuşmuyor.")
            record = dict(zip(COLUMNS, tags, strict=True))
            for key, sequence in record.items():
                try:
                    if len(sequence) != len(gold):
                        raise ValueError
                    spans(sequence)
                except ValueError as exc:
                    raise ValueError(f"{row['id']} için {key} tahmini geçersiz.") from exc
            predictions[row["id"]] = record
    if counts != COUNTS:
        raise ValueError("Tahmin dosyasında eksik değerlendirme kayıtları var.")
    return predictions


class Archive:
    def __init__(self):
        try:
            self.rows = _read_rows()
            self.predictions = _read_predictions(self.rows)
        except (OSError, EOFError, CompressionError, csv.Error, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Anonim veri veya tahmin dosyası okunamadı. {exc}") from exc

    def _score(self, key):
        hits = total = 0
        for row in self.rows["okur"]:
            gold = set(map(tuple, to_spans(row["label_ids"])))
            predicted = spans(self.predictions[row["id"]][key])
            hits += len(gold & predicted)
            total += len(gold) + len(predicted)
        return 2 * hits / total

    def scores(self, head, seed):
        """Okur kümesi tam eşleşme mikro F1'i. Tohum verilmezse üç F1'in ortalaması."""
        if (not isinstance(head, str) or head not in HEADS
                or (seed is not None and (type(seed) is not int or seed not in SEEDS))):
            raise ValueError("H0–H8 başlıklarından birini ve geçerli bir eğitim tohumunu seçin.")
        seeds = SEEDS if seed is None else (seed,)
        return {enc: mean(self._score(f"{enc}_{head}_{s}") for s in seeds) for enc in ENCODERS}
