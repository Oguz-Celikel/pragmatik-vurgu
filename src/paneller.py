"""Anonim BIO kayıtlarını ve son eğitimde kullanılan okur testini salt okunur göster."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from bio import to_spans
from tahmin import MODELS, SEEDS

PARTS = {"train": "Eğitim", "dev": "Doğrulama", "test": "Masal testi",
         "okur": "Okur testi", "ood": "Alan dışı"}
HEADS = ("Doğrusal", "Doğrusal + CRF", "Doğrusal + CRF + SCL", "BiGRU + CRF",
         "BiLSTM + CRF", "BiGRU + CRF + SCL", "BiLSTM + CRF + SCL", "BiGRU", "BiLSTM")
COLORS = {"O": "#E3EFF9", "B": "#80F1D8", "I": "#FFCA80"}


def label(text="", name=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(name)
    widget.setWordWrap(True)
    widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return widget


def line(layout, *items):
    bar = QHBoxLayout()
    for item in items:
        if item is None:
            bar.addStretch()
        else:
            bar.addWidget(item)
    layout.addLayout(bar)
    return bar


class Panel(QDialog):
    """Üst çubuğu görünmeyen macOS pencerelerinde de kapatma denetimi sun."""
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setStyleSheet("""
            QLabel#lead { font-size:19px; font-weight:600; color:#80F1D8; }
            QLabel#hint { font-size:15px; color:#BCD4ED; }
            QPushButton#closePanel { color:#0B2C52; background:#80F1D8; font-weight:700; }
            QSpinBox, QLineEdit { border:1px solid #6585A5; border-radius:7px;
                background:#153D66; color:white; padding:7px; font-size:16px; }
            QHeaderView::section { padding:5px; font-size:15px; }
        """)
        self.body = QVBoxLayout(self)
        self.body.setSpacing(12)
        self.body.setContentsMargins(22, 18, 22, 18)
        self.close_btn = QPushButton("Kapat")
        self.close_btn.setObjectName("closePanel")
        self.close_btn.setAutoDefault(False)
        self.close_btn.clicked.connect(self.close)
        shortcut = QShortcut(QKeySequence.StandardKey.Close, self)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(self.close)
        keys = QKeySequence("Ctrl+W").toString(QKeySequence.NativeText)
        self.close_btn.setToolTip(f"Pencereyi kapat · Esc · {keys}")
        line(self.body, label(title, "title"), self.close_btn).setStretch(0, 1)


class RecordsDialog(Panel):
    def __init__(self, parent, data, reader=False):
        super().__init__(parent, "Kör test · Okur etiketleri" if reader else "Veriyi incele")
        self.resize(1060, 660)
        self.data = data
        self.reader = reader
        self.body.addWidget(label(
            "Bir okur 24 masaldan 120 cümleyi öneri görmeden etiketledi. "
            "Son eğitimde aynı etiketler yeniden kullanıldı. Sütunlar sözcük konumlarını gösterir." if reader else
            "Ham metin paylaşılmadığı için her sütun bir sözcüğün cümledeki yerini gösterir. "
            "Eğitim kayıtlarında yalnızca referans etiketler bulunur.", "hint"))
        self.part, self.source, self.count = QComboBox(), QComboBox(), QComboBox()
        for key, title in PARTS.items():
            self.part.addItem(f"{title}  ·  {len(data.rows[key])}", key)
        self.part.setCurrentIndex(self.part.findData("okur" if reader else "test"))
        self.count.addItems(["Tüm vurgular", "Tek vurgu", "Birden çok vurgu"])
        self.search = QLineEdit()
        self.search.setPlaceholderText("Kayıt kimliği ara")
        self.search.setClearButtonEnabled(True)
        line(self.body, self.part, self.source, self.count, self.search).setStretch(3, 1)
        self.part.setVisible(not reader)
        self.head = QComboBox()
        for i, name in enumerate(HEADS):
            self.head.addItem(f"H{i}   {name}", f"H{i}")
        self.head.setCurrentIndex(3)
        self.seed = QComboBox()
        for seed in SEEDS:
            self.seed.addItem(str(seed), seed)
        self.seed.setCurrentIndex(self.seed.findData(parent.seed.currentData()))
        self.number = QSpinBox()
        self.number.setKeyboardTracking(False)
        self.prev, self.next = QPushButton("Önceki"), QPushButton("Sonraki")
        for button in (self.prev, self.next):
            button.setAutoDefault(False)
        line(self.body, self.head, QLabel("Tohum"), self.seed, None,
             self.prev, self.number, self.next)
        for widget, name in ((self.part, "Veri kümesi"), (self.source, "Masal" if reader else "Kaynak"),
                             (self.count, "Vurgu sayısı"), (self.search, "Kayıt kimliği"),
                             (self.seed, "Tohum"), (self.head, "Başlık"), (self.number, "Kayıt sırası")):
            widget.setAccessibleName(name)
        self.scores = label("", "lead")
        self.scores.setVisible(reader)
        self.body.addWidget(self.scores)
        self.info = label("", "lead" if not reader else "")
        self.body.addWidget(self.info)
        self.table = QTableWidget()
        self.table.setAccessibleName("Sözcük konumlarına göre BIO etiketleri")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setMinimumSectionSize(46)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setMinimumHeight(168)
        self.body.addWidget(self.table, 1)
        self.spans = label()
        self.body.addWidget(self.spans)
        self.body.addWidget(label("B   Vurgu başlangıcı      I   Vurgu devamı      O   Vurgu dışı"
                                   "      •      Konumlar 1’den başlar. İki sınır da aralığa dahildir.", "hint"))
        self.part.currentIndexChanged.connect(self.update_sources)
        self.source.currentIndexChanged.connect(self.filter_rows)
        self.count.currentIndexChanged.connect(self.filter_rows)
        self.search.textChanged.connect(self.filter_rows)
        self.prev.clicked.connect(self.number.stepDown)
        self.next.clicked.connect(self.number.stepUp)
        self.number.valueChanged.connect(self.show_row)
        self.head.currentIndexChanged.connect(self.change_run)
        self.seed.currentIndexChanged.connect(self.change_run)
        self.update_sources()
        self.change_run()

    def update_sources(self):
        self.items = self.data.rows[self.part.currentData()]
        self.field = "group" if self.reader else "source"
        with QSignalBlocker(self.source):
            self.source.clear()
            self.source.addItem("Tüm masallar" if self.reader else "Tüm kaynaklar")
            for name in sorted({r[self.field] for r in self.items}):
                self.source.addItem(name, name)
        self.head.setEnabled(self.part.currentData() != "train")
        self.seed.setEnabled(self.head.isEnabled())
        self.filter_rows()

    def filter_rows(self):
        src, count = self.source.currentData(), self.count.currentIndex()
        term = self.search.text().strip().casefold()
        self.filtered = [r for r in self.items
                         if (not src or r[self.field] == src) and term in r["id"].casefold()
                         and (not count or min(2, r["label_ids"].count(1)) == count)]
        total = len(self.filtered)
        with QSignalBlocker(self.number):
            self.number.setRange(int(bool(total)), total)
            self.number.setSuffix(f" / {total}")
            self.number.setValue(self.number.minimum())
        self.number.setEnabled(bool(total))
        self.show_row()

    def change_run(self):
        if self.reader:
            h, s = self.head.currentData(), self.seed.currentData()
            current, mean = self.data.scores(h, s), self.data.scores(h, None)
            def summary(scores):
                return "    ·    ".join(f"{MODELS[k]}  %{v*100:.2f}" for k, v in scores.items()).replace(".", ",")
            self.scores.setText(f"120 cümlede mikro F1    ·    Tohum {s}    {summary(current)}\n"
                                f"Üç tohumun ortalaması    {summary(mean)}")
        self.show_row()

    def show_row(self):
        index = self.number.value() - 1
        self.prev.setEnabled(index > 0)
        self.next.setEnabled(index + 1 < len(self.filtered))
        self.table.clear()
        self.table.setColumnCount(0)
        self.table.setRowCount(0)
        self.spans.clear()
        if not self.filtered:
            self.info.setText("Eşleşen kayıt yok. Aramayı veya süzgeçleri değiştirin.")
            return
        record = self.filtered[index]
        mode = "Tekil onay" if record["approval_mode"] == "individual" else "Toplu onay"
        self.info.setText(f"{record['id']}     ·     {record['source']}     ·     {mode}     ·     "
                          f"{record['length']} sözcük     ·     {record['label_ids'].count(1)} vurgu")
        rows = {"Okur" if self.part.currentData() == "okur" else "Referans": record["label_ids"]}
        if record["id"] in self.data.predictions:
            preds = self.data.predictions[record["id"]]
            for enc, name in MODELS.items():
                key = f"{enc}_{self.head.currentData()}_{self.seed.currentData()}"
                rows[name] = ["OBI".index(t) for t in preds[key]]
        self.table.setColumnCount(record["length"])
        self.table.setRowCount(len(rows))
        self.table.setVerticalHeaderLabels(list(rows))
        ranges = []
        for i, (name, tags) in enumerate(rows.items()):
            spans = [str(a + 1) if b == a + 1 else f"{a + 1}–{b}" for a, b in to_spans(tags)]
            ranges.append(f"{name}    {', '.join(spans) or 'Vurgu yok'}")
            for j, tag in enumerate(tags):
                code = "OBI"[tag]
                item = QTableWidgetItem(code)
                item.setBackground(QColor(COLORS[code]))
                item.setForeground(QColor("#0B2C52"))
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.horizontalScrollBar().setValue(0)
        self.spans.setText("Vurgu konumları     •     " + "      |      ".join(ranges))
