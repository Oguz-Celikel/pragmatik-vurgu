"""Masal testindeki anonim sözcük konumlarının kayıtlı t-SNE izdüşümleri."""
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from paneller import Panel, label
from tahmin import MODELS


RESULTS = Path(__file__).resolve().parents[1] / "sonuclar"
LAYERS = {"kodlayici": "Kodlayıcı çıkışı", "scl": "H5 · SCL izdüşümü"}
COLORS = {"O": "#B7DDFF", "B": "#80F1D8", "I": "#FFC479"}
TAGS = {"O": "Vurgu dışı", "B": "Vurgu başlangıcı", "I": "Vurgu devamı"}


def load_maps(rows):
    """Konumlar dosyada sıfırdan, arayüzde birden başlar."""
    points = json.loads((RESULTS / "tsne-noktalar.json").read_bytes())
    refs = {row["id"]: row["label_ids"] for row in rows}
    keys = [f"{enc}_{layer}" for enc in MODELS for layer in LAYERS]
    seen = set()
    for point in points:
        uid, i = point["id"], point["word_index"]
        tags = refs.get(uid, [])
        if (type(i) is not int or not 0 <= i < len(tags) or (uid, i) in seen
                or point["label"] != "OBI"[tags[i]]):
            raise ValueError("Haritadaki sözcük konumu masal testiyle eşleşmiyor.")
        seen.add((uid, i))
        for key in keys:
            x, y = point[key]
            if not (isfinite(x) and isfinite(y)):
                raise ValueError("Geçersiz t-SNE koordinatı.")
    if Counter(p["label"] for p in points) != {"O": 153, "B": 153, "I": 153}:
        raise ValueError("Haritada her BIO sınıfından 153 konum bulunmalı.")
    with (RESULTS / "komsuluk.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = {r["gosterim"]: (int(r["genislik"]), float(r["oran"])) for r in csv.DictReader(stream)}
    if any(k not in metrics or not 0 <= metrics[k][1] <= 1 for k in keys):
        raise ValueError("Sözcük haritasının komşuluk oranları eksik veya geçersiz.")
    return points, metrics


class MapCanvas(QWidget):
    picked = Signal(int)

    def __init__(self, points, encoder):
        super().__init__()
        self.points = points
        self.encoder = encoder
        self.layer = "scl"
        self.selected = 0
        self.setAccessibleName(f"{MODELS[encoder]} sözcük haritası")
        self.setMinimumSize(250, 175)
        self.setCursor(Qt.CrossCursor)

    def project(self):
        """İki ekseni aynı ölçekte tut ve seçili işaret için kenar boşluğu bırak."""
        key = f"{self.encoder}_{self.layer}"
        coords = [p[key] for p in self.points]
        xs, ys = zip(*coords)
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        scale = min((self.width() - 36) / max(1e-6, max(xs) - min(xs)),
                    (self.height() - 36) / max(1e-6, max(ys) - min(ys)))
        return [QPointF(self.width()/2 + (x - cx)*scale, self.height()/2 - (y - cy)*scale)
                for x, y in coords]

    def paintEvent(self, event):
        positions = self.project()
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#10365C"))
        painter.drawRoundedRect(self.rect(), 12, 12)
        font = self.font()
        font.setBold(True)
        font.setPixelSize(max(9, min(13, self.height() // 33)))
        painter.setFont(font)
        for point, xy in zip(self.points, positions):
            painter.setPen(QColor(COLORS[point["label"]]))
            painter.drawText(QRectF(xy.x()-8, xy.y()-9, 16, 18), Qt.AlignCenter, point["label"])
        xy = positions[self.selected]
        painter.setPen(QColor("#0B2C52"))
        painter.setBrush(QColor("white"))
        painter.drawEllipse(xy, 12, 12)
        font.setPixelSize(15)
        painter.setFont(font)
        painter.drawText(QRectF(xy.x()-12, xy.y()-12, 24, 24), Qt.AlignCenter,
                         self.points[self.selected]["label"])
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            distance, index = min(((xy - event.position()).manhattanLength(), i)
                                  for i, xy in enumerate(self.project()))
            if distance < 14:
                self.picked.emit(index)


class MapDialog(Panel):
    def __init__(self, parent, data):
        points, metrics = load_maps(data.rows["test"])
        super().__init__(parent, "Sözcük haritası")
        self.points, self.metrics = points, metrics
        self.resize(1100, 700)
        self.layer = QComboBox()
        self.layer.setAccessibleName("Gösterim katmanı")
        for key, name in LAYERS.items():
            self.layer.addItem(name, key)
        self.layer.setCurrentIndex(self.layer.findData("scl"))
        legend = label()
        legend.setTextFormat(Qt.RichText)
        legend.setText(" &nbsp; &nbsp; ".join(
            f'<b style="color:{COLORS[k]}">{k}</b> &nbsp;{name}' for k, name in TAGS.items()))
        controls = QHBoxLayout()
        controls.addWidget(legend, 1)
        controls.addWidget(self.layer)
        self.body.addLayout(controls)

        plots = QHBoxLayout()
        plots.setSpacing(16)
        self.graphs = {}
        self.choose = QComboBox()
        self.choose.setAccessibleName("Masal testinde cümle ve sözcük konumu")
        for p in points:
            self.choose.addItem(f"{p['id']}   ·   {p['word_index'] + 1}. sözcük")
        for enc, name in MODELS.items():
            canvas = MapCanvas(points, enc)
            canvas.picked.connect(self.choose.setCurrentIndex)
            measure = label()
            column = QVBoxLayout()
            column.addWidget(label(name, "lead"))
            column.addWidget(canvas, 1)
            column.addWidget(measure)
            plots.addLayout(column, 1)
            self.graphs[enc] = canvas, measure
        self.body.addLayout(plots, 1)

        self.detail = label()
        selection = QHBoxLayout()
        selection.addWidget(self.choose)
        selection.addWidget(self.detail, 1)
        self.body.addLayout(selection)
        self.body.addWidget(label(
            "Her sınıftan 153 konum seçildi. Bir harfe tıklayarak aynı konumu iki haritada da bulabilirsiniz. "
            "Her t-SNE haritası ayrı hesaplandı. Komşu uyumu, özgün uzaydaki en yakın 10 komşu içinde "
            "aynı etiketi taşıyanların ortalama oranıdır.", "hint"))
        self.choose.currentIndexChanged.connect(self.pick)
        self.layer.currentIndexChanged.connect(self.refresh)
        self.refresh()
        self.pick(self.choose.currentIndex())

    def refresh(self):
        layer = self.layer.currentData()
        for enc, (canvas, measure) in self.graphs.items():
            canvas.layer = layer
            dim, rate = self.metrics[f"{enc}_{layer}"]
            measure.setText(f"{dim} boyut    ·    Komşu uyumu  %{100 * rate:.2f}".replace(".", ","))
            canvas.update()

    def pick(self, index):
        tag = self.points[index]["label"]
        self.detail.setText(f"Konum {index+1} / {len(self.points)}     ·     Referans {tag}   {TAGS[tag]}")
        for canvas, _ in self.graphs.values():
            canvas.selected = index
            canvas.update()
