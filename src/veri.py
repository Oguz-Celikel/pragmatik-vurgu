"""Metinler yerine kayıtlı sözcük vektörlerini ve onaylı BIO hedeflerini yükle."""
import gzip
import json
from pathlib import Path

import torch

from hedef import check_row
from kodlayici import BASE, DIMS, sha

DATA = BASE / "deney"
INFO = json.loads((DATA / "vektorler.json").read_bytes())


def verified(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} bulunamadı. Dosyayı ve yolunu kontrol edin. Tam eğitim vektörleri GitHub deposunda yer almıyor.")
    if sha(path) != INFO[path.name]:
        raise ValueError(f"Dosya özeti uyuşmuyor: {path.name}")
    return path


def read_rows():
    with gzip.open(verified(DATA / "veri.json.gz"), "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    if {k: len(v) for k, v in rows.items()} != dict(train=8015, dev=324, test=354, ood=200, okur=120):
        raise ValueError("Küme sayıları 19 Aralık kaydı ile uyuşmuyor.")
    for part, items in rows.items():
        for item in items:
            check_row(item)
            if item["partition"] != part or any(
                    not 0 <= item[k] <= INFO["rows"] - item["length"] for k in ("start", "raw_start")):
                raise ValueError(f"Kayıt sınırları hatalı: {item['id']}")
    check_groups(rows)
    return rows


def check_groups(rows):
    seen = set()
    for part, items in rows.items():
        groups = {r["group"] for r in items}
        if not groups or groups & seen:
            raise ValueError(f"Boş bölüm veya ortak masal bulundu: {part}")
        seen.update(groups)


def load(encoder, directory=None):
    rows = read_rows()
    if directory is not None:
        file = verified(Path(directory) / (encoder + ".pt"))
        matrix = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        n = INFO["rows"]
    else:
        # Mini örnek yalnızca eğitim akışını denetler. Test puanı üretmez.
        matrix = torch.load(verified(DATA / "mini.pt"), map_location="cpu", weights_only=True)[encoder]
        rows = {k: rows[k][:size] for k, size in INFO["mini"].items()}
        n = 0
        for part in rows.values():
            for row in part:
                row.update(start=n, raw_start=n)
                n += row["length"]
    if matrix.shape != (n, DIMS[encoder]) or matrix.dtype != torch.float32:
        raise ValueError("Vektörlerin boyutu veya sayısal türü farklı.")
    return rows, matrix


def split(data, mode):
    """Masal ayrımını koru. Yeniden incelenen 100 cümle çapraz doğrulamada hep eğitimde."""
    train = data["train"]
    if mode.startswith("fold"):
        k = int(mode[-1])
        selected = [r for r in train if "fold" in r]
        rows = {"train": [], "dev": [], "test": []}
        for row in selected:
            fold = row["fold"]
            if fold == -1:
                continue
            key = "test" if fold == k else "dev" if fold == (k + 1) % 5 else "train"
            rows[key].append(dict(row, partition=key))
        rows["train"].extend(r for r in selected if r["fold"] == -1)
        check_groups(rows)
        return rows
    if mode in ("n25", "n50", "n75"):
        train = [r for r in train if r["portion"] <= int(mode[1:])]
    if mode == "individual":
        train = [r for r in train if r["approval_mode"] == "individual"]
    return dict(data, train=train)
