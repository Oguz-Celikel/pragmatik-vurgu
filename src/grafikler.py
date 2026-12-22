"""Son ölçümlerden dört şekil üretir. Ağ erişimi veya model ağırlığı gerekmez.

t-SNE için son deneyde hesaplanmış koordinatlar kullanılır. Bu program yeni
bir izdüşüm öğrenmez ve komşuluk oranlarını iki boyutlu haritada ölçmez.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sonuclar"
INK, SOFT, GRID = "#102E4A", "#445D72", "#D9E4EB"
BLUE, ORANGE, TEAL = "#075C88", "#B24C08", "#00766D"
MODELS = [("berturk", "BERTurk", BLUE, "o"), ("bilge", "Bilge-embedding-1B", ORANGE, "s")]


def rows(file):
    with (DATA / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tr(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def canvas(title, subtitle, note, height=7):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.055, .94, title, color=INK, fontsize=21, weight="bold", va="top")
    fig.text(.055, .863, subtitle, color=SOFT, fontsize=12, va="top")
    fig.text(.055, .045, note, color=SOFT, fontsize=10.5, va="bottom")
    return fig


def style(ax, grid="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)


def compare():
    scores = {(r["encoder"], r["part"]): float(r["f1_pct"])
              for r in rows("ana-ortalama.csv") if r["head"] == "H3"}
    fig = canvas("Masal, okur ve alan dışı testlerinde vurgu tespiti",
                 "Ortak BiGRU + CRF başlığı (H3) ile üç eğitimin ortalama tam eşleşme mikro F1 puanı",
                 "Masal ve okur testlerinde hem cümleler hem de etiketleme koşulları değişiyor. Alan dışı test, tweet ve ürün yorumlarını içeriyor.")
    ax = fig.add_axes([.12, .21, .84, .56])
    style(ax)
    for j, (enc, label, color, _) in enumerate(MODELS):
        values = [scores[enc, part] for part in ("test", "okur", "ood")]
        bars = ax.bar([i + (j - .5) * .29 for i in range(3)], values, width=.26, label=label, color=color)
        ax.bar_label(bars, labels=[tr(v) for v in values], padding=5, color=color, weight="bold", fontsize=13)
    ax.set_xticks(range(3), ["Masal testi\n354 cümle", "Okur testi\n120 cümle", "Alan dışı test\n200 metin"])
    ax.set(ylim=(0, 100), ylabel="Tam eşleşme mikro F1 (%)")
    ax.legend(loc="upper right", ncols=2)
    return fig


def learning():
    data = sorted((r for r in rows("gecmis.csv") if r["run"] == "berturk_H3_42_main"),
                  key=lambda r: int(r["epoch"]))
    epochs = [int(r["epoch"]) for r in data]
    train = [float(r["train_loss"]) for r in data]
    dev = [float(r["dev_loss"]) for r in data]
    f1 = [float(r["dev_f1"]) * 100 for r in data]
    fig = canvas("En düşük kayıp ve en yüksek F1 farklı dönemlerde",
                 "BERTurk · BiGRU + CRF (H3) · Tohum 42 · 324 doğrulama cümlesi",
                 "Seçim ölçütü doğrulama F1’idir. Eğitim kaybı düşerken doğrulama kaybının yükselmesi aşırı uyuma işaret ediyor.")
    a, b = [fig.add_axes([x, .215, .38, .5]) for x in (.105, .59)]
    for ax, values, best, title in [(a, dev, min(dev), "Sözcük başına kayıp"),
                                    (b, f1, max(f1), "Doğrulama mikro F1 (%)")]:
        style(ax)
        epoch = epochs[values.index(best)]
        ax.set_title(title, loc="left", pad=15, weight="bold")
        ax.set_xticks(epochs)
        ax.set_xlabel("Eğitim dönemi", labelpad=10)
        ax.axvline(epoch, ls="--", lw=1.3, color=TEAL)
        ax.plot(epochs, values, color=ORANGE, marker="s", lw=2.4, label="Doğrulama")
        ax.scatter(epoch, best, s=130, color=TEAL, edgecolor="white", zorder=4)
        text = tr(best, 4) if ax is a else "%" + tr(best)
        ax.annotate(f"{epoch}. dönem  ·  {text}", (epoch, best), xytext=(70, 32) if ax is a else (0, 18),
                    textcoords="offset points", ha="center", weight="bold", color=TEAL,
                    bbox=dict(facecolor="white", edgecolor="none", pad=2))
    a.plot(epochs, train, color=BLUE, marker="o", lw=2.4, label="Eğitim")
    a.set_ylim(.025, .30)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v)))
    a.legend(loc="lower left", ncols=2, fontsize=10)
    b.set_ylim(70, 80)
    return fig


def components():
    data = {(r["left"], r["right"]): r for r in rows("farklar.csv") if r["part"] == "okur"}
    tests = [("H3", "H1", "BiGRU ekleme"), ("H4", "H1", "BiLSTM ekleme"),
             ("H3", "H7", "BiGRU ile CE → CRF"), ("H4", "H8", "BiLSTM ile CE → CRF"),
             ("H5", "H3", "BiGRU ile SCL"), ("H6", "H4", "BiLSTM ile SCL")]
    fig = canvas("Okur testinde katmanların katkısı",
                 "Noktalar üç tohumun ortalama F1 farkını, çizgiler %95 güven aralığını gösteriyor.",
                 "24 masalda 10.000 eşleştirilmiş yeniden örnekleme. Sıfırı kapsayan aralıklar, farkın yönünü kesinleştirmiyor.")
    ax = fig.add_axes([.34, .20, .54, .51])
    style(ax, grid="x")
    ax.axvline(0, ls="--", lw=1.4, color=SOFT)
    for j, (enc, label, color, shape) in enumerate(MODELS):
        for i, (left, right, _) in enumerate(tests):
            r = data[f"{enc}_{left}", f"{enc}_{right}"]
            x, lo, hi = [float(r[k]) for k in ("delta_pp", "lo95_pp", "hi95_pp")]
            y = -i + (.15 if j == 0 else -.15)
            ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], color=color, marker=shape, lw=2,
                        capsize=4, markersize=7, label=label if i == 0 else None)
            ax.text(1.04, y, f"{x:+.2f}".replace(".", ","), transform=ax.get_yaxis_transform(),
                    color=color, va="center", weight="bold")
    ax.set_yticks([-i for i in range(len(tests))], [f"{v}  ({l} − {r})" for l, r, v in tests])
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set(xlim=(-6, 15), ylim=(-5.55, .55), xlabel="Tam eşleşme mikro F1 farkı (puan)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncols=2)
    return fig


def projection():
    points = json.loads((DATA / "tsne-noktalar.json").read_text(encoding="utf-8"))
    rates = {r["gosterim"]: 100 * float(r["oran"]) for r in rows("komsuluk.csv")}
    styles = [("O", "Vurgu dışı", BLUE, "o"), ("B", "Başlangıç", ORANGE, "^"), ("I", "Devam", TEAL, "X")]
    fig = canvas("Sözcüklerin iki boyutlu t-SNE gösterimi",
                 "459 sözcük konumunda, özgün uzaydaki en yakın 10 komşu içinde aynı etiketi taşıyanların ortalama oranı.",
                 "Haritalar ayrı hesaplandı. Eksenler paneller arasında karşılaştırılamaz. Sağ sütuna geçerken birden fazla katman değişiyor.", height=9)
    handles = [Line2D([], [], marker=m, color=c, lw=0, markersize=9, label=f"{t}  {name}")
               for t, name, c, m in styles]
    fig.legend(handles=handles, ncols=3, loc="upper center", bbox_to_anchor=(.5, .826))
    for i, (enc, label, _, _) in enumerate(MODELS):
        for j, (key, desc) in enumerate([("kodlayici", "Kodlayıcı"), ("scl", "H5 · SCL izdüşümü")]):
            ax = fig.add_axes([.055 + j * .46, .455 - i * .347, .43, .262])
            ax.set_facecolor("#F4F8FA")
            ax.spines[:].set_visible(False)
            ax.set(xticks=[], yticks=[])
            field = f"{enc}_{key}"
            ax.set_title(f"{label}    /    {desc}", loc="left", fontsize=12, pad=10, weight="bold")
            ax.set_title("%" + tr(rates[field]), loc="right", color=TEAL, fontsize=13, pad=10, weight="bold")
            for tag, _, c, marker in styles:
                xy = [p[field] for p in points if p["label"] == tag]
                if len(xy) != 153:
                    raise ValueError(f"{tag} sınıfındaki konum sayısı 153 olmalı.")
                ax.scatter(*zip(*xy), s=20, c=c, marker=marker, alpha=.83, edgecolors="none")
            ax.set_aspect("equal", adjustable="datalim")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cikti", type=Path, default=ROOT / "ciktilar" / "grafikler")
    parser.add_argument("--dpi", type=int, default=180, help="PNG çözünürlüğü")
    args = parser.parse_args()
    args.cikti.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "text.color": INK, "xtick.color": SOFT,
                         "ytick.color": SOFT, "legend.frameon": False})
    for name, plot in [("01-h3", compare), ("02-ogrenme", learning),
                       ("03-katmanlar", components), ("04-tsne", projection)]:
        target = args.cikti / f"{name}.png"
        fig = plot()
        fig.savefig(target, dpi=args.dpi)
        plt.close(fig)
        print(target)


if __name__ == "__main__":
    main()
