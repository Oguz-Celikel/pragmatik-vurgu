"""19 Aralık deneyleri. Varsayılan olarak 24 + 6 cümlelik çevrimdışı deneme çalışır."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import random

import torch

from dogal_egitim_baslik import Head
from hedef import supervised_loss
from islemler import aux_focal, base_loss, batches, evaluate, inputs, reduce_lr, scores, tensors
from kodlayici import DIMS
from veri import load, split

HEADS = tuple(f"H{i}" for i in range(9))
SEEDS = (42, 43, 44)
CONTROLS = ("raw", "title", "edat", "raw_title", "raw_edat", "individual")
EXTRA = ("n25", "n50", "n75", "plateau", "focal")
FOLDS = tuple(f"fold{i}" for i in range(5))
MODES = ("main", *CONTROLS, *EXTRA, *FOLDS)


def jobs():
    for encoder in DIMS:
        for mode in MODES:
            for head in HEADS if mode == "main" else ("H3",):
                for seed in SEEDS:
                    yield encoder, head, seed, mode


def objective(net, e, hidden, y, mask, train, ids, mode):
    """Karşılaştırma için saf etiketleme kaybını ayrıca kaydet."""
    plain = base_loss(net, e, y, mask)
    loss = plain
    if "title" in mode or "edat" in mode:
        loss = supervised_loss(
            e, [train[i] for i in ids], crf=net.crf,
            title_weight=0.1 if "title" in mode else 0.0,
            postposition_weight=0.1 if "edat" in mode else 0.0,
        )
    if mode == "focal":
        loss = plain + 0.1 * aux_focal(e, y, mask)
    scl, pairs = net.scl_loss(hidden, y, mask)
    if net.scl is not None:
        loss = loss + 0.1 * scl
    return loss, plain, scl, pairs


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train(job, data, vectors, folder, mini):
    encoder, head, seed, mode = job
    rows = split(data, mode)
    tr = rows["train"]
    normalize = not mode.startswith("raw")
    if any(r["partition"] != "train" for r in tr):
        raise ValueError("Eğitim kümesinde yabancı kayıt var.")
    torch.manual_seed(seed)
    random.seed(seed)
    net = Head(DIMS[encoder], head)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    xy = inputs(tr, vectors, normalize)
    dev_xy = inputs(rows["dev"], vectors, normalize)
    history, pair_log = [], []
    best, chosen, low = -1, 0, math.inf
    epochs = 2 if mini else 20
    folder.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, epochs + 1):
        net.train()
        total = n = target = contrast = 0
        for step, ids in enumerate(batches(tr, seed * 1000 + epoch)):
            x, y, mask = tensors(xy, ids)
            opt.zero_grad(set_to_none=True)
            e, hidden = net(x, mask)
            loss, plain, scl, count = objective(net, e, hidden, y, mask, tr, ids, mode)
            if net.scl is not None:
                pair_log.append(dict(epoch=epoch, batch=step, O=count[0], B=count[1], I=count[2]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            words = int(mask.sum())
            n += words
            total += words * plain.item()
            target += words * loss.item()
            contrast += words * scl.item()
        dev, _ = evaluate(net, rows["dev"], dev_xy)
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=total / n,
                            train_objective=target / n, scl_loss=contrast / n,
                            dev_loss=dev["loss"], dev_f1=dev["f1"]))
        # Eşit F1 varsa ilk dönemi koru. Test kümesi seçimde kullanılmaz.
        if dev["f1"] > best:
            best, chosen = dev["f1"], epoch
            torch.save(net.state_dict(), folder / "best_head.pt")
        if dev["loss"] < low:
            low = dev["loss"]
        elif mode == "plateau":
            reduce_lr(opt)
        if epoch - chosen >= 3:
            break
    save_csv(folder / "history.csv", history)
    if pair_log:
        save_csv(folder / "scl_pairs.csv", pair_log)
    net.load_state_dict(torch.load(folder / "best_head.pt", weights_only=True, map_location="cpu"))
    stats = dict(encoder=encoder, head=head, seed=seed, variant=mode, mini=mini,
                 train_size=len(tr), best_epoch=chosen, epochs=len(history),
                 params=sum(p.numel() for p in net.parameters()))
    subsets = ["dev"]
    if not mini and mode not in EXTRA:
        subsets.append("test")
        if mode not in FOLDS:
            subsets.append("ood")
        if mode == "main":
            subsets.append("okur")
    predictions = {}
    for part in subsets:
        rs = rows[part]
        stats[part], predictions[part] = evaluate(net, rs, inputs(rs, vectors, normalize))
        if part == "ood":
            for key, source in (("tweet", "Tweet"), ("yorum", "Ürün yorumu")):
                stats[key] = scores([r for r in rs if r["source"] == source], predictions[part])
    if stats["dev"]["f1"] != best:
        raise ValueError("Kaydedilen başlığın doğrulama puanı beklenenden farklı.")
    for filename, obj in (("result", stats), ("predictions", predictions)):
        (folder / f"{filename}.json").write_text(
            json.dumps(obj, indent=2 if filename == "result" else None, allow_nan=False) + "\n",
            encoding="utf-8")
    if mini:
        first, last = history[0]["train_loss"], history[-1]["train_loss"]
        summary = f"eğitim kaybı {first:.4f} → {last:.4f}  doğrulama {len(rows['dev'])} cümle"
    else:
        summary = "  ".join(f"{p} %{stats[p]['f1'] * 100:.2f}" for p in subsets)
    print(f"{folder.name}  eğitim {len(tr)}  seçilen dönem {chosen}/{len(history)}  {summary}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vektorler", type=Path, help="Tam eğitim için harici vektorler klasörünün yolu")
    parser.add_argument("--model", choices=DIMS)
    parser.add_argument("--baslik", choices=HEADS)
    parser.add_argument("--tohum", type=int, choices=SEEDS)
    parser.add_argument("--kosul", choices=MODES)
    parser.add_argument("--tum", action="store_true", help="150 eğitimin tamamı")
    parser.add_argument("--cikti", type=Path, default=Path("ciktilar"), help="Yeni koşuların ana dizini")
    args = parser.parse_args()
    mini = args.vektorler is None
    if args.tum:
        if mini or any((args.model, args.baslik, args.tohum, args.kosul)):
            parser.error("--tum için yalnız --vektorler ve isteğe bağlı --cikti kullanın.")
        plan = list(jobs())
    else:
        job = (args.model or "berturk", args.baslik or "H3", args.tohum or 42, args.kosul or "main")
        if job not in set(jobs()) or (mini and job[3] != "main"):
            parser.error("Ek koşulları --baslik H3 --vektorler vektorler ile çalıştırın.")
        plan = [job]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prefix = "mini" if mini else "egitim"
    path = args.cikti / (prefix + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    if mini:
        print("Küçük çalışma testi • 24 eğitim, 6 doğrulama. Makale puanı üretmez.")
    print(f"{len(plan)} koşu • {path}", flush=True)
    last = None
    try:
        for job in plan:
            if job[0] != last:
                data, vectors = load(job[0], args.vektorler)
                last = job[0]
            train(job, data, vectors, path / "_".join(map(str, job)), mini)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Deney başlatılamadı veya tamamlanamadı. {exc}\n")


if __name__ == "__main__":
    main()
