"""H3 için Qt arayüzü. Çıkarımı ayrı bir süreçte tahmin.py yürütür."""
from html import escape
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PySide6.QtCore import QEvent, QFileInfo, QLibraryInfo, QProcess, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QComboBox, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from bio import to_spans
from inceleme import Archive
from paneller import RecordsDialog
from harita import MapDialog
from tahmin import MODELS, SAMPLE, SEEDS

STYLE = """
QWidget { background:#0B2C52; color:white; font-size:16px; }
QLabel { background:transparent; color:#D7EAFB; }
QLabel#title { font-size:32px; color:white; font-weight:700; }
QLabel#name { font-size:21px; color:#80F1D8; font-weight:bold; }
QLabel#phrase { font-size:24px; color:white; }
QPushButton, QComboBox { background:#153D66; border:1px solid #6585A5;
    border-radius:8px; padding:8px 12px; }
QPushButton:hover, QComboBox:hover { border-color:#80F1D8; }
QPushButton:disabled, QComboBox:disabled { color:#90AAC3; }
QPushButton:focus, QComboBox:focus { border-color:#80F1D8; }
QPushButton#run { background:#80F1D8; color:#0B2C52; font-weight:bold;
    font-size:19px; padding:12px 20px; }
QLineEdit { color:#0B2C52; background:white; border:2px solid white;
    border-radius:8px; padding:10px; font-size:21px; }
QLineEdit:read-only { background:#E4EFF8; border-color:#E4EFF8; }
QLineEdit:focus { border-color:#80F1D8; }
QFrame#card { background:#153D66; border:1px solid #51779A; border-radius:12px; }
QScrollArea { border:none; }
QTableWidget { background:white; gridline-color:white; border:0; font-size:17px; }
QHeaderView::section { color:#0B2C52; background:#D7EAFB; border:1px solid white;
    font-size:16px; font-weight:bold; padding:7px; }
"""


def create_app(argv):
    """macOS'ta gizli işaretlenmiş Qt eklentilerini yalnız bu oturumda görünür kıl."""
    plugins = Path(QLibraryInfo.path(QLibraryInfo.PluginsPath)) / "platforms"
    temp = None
    if sys.platform == "darwin" and QFileInfo(str(plugins / "libqcocoa.dylib")).isHidden():
        temp = TemporaryDirectory(prefix="vurgu-qt-")
        links = Path(temp.name) / "platforms"
        links.mkdir()
        for plugin in plugins.glob("*.dylib"):
            (links / plugin.name).symlink_to(plugin)
        QApplication.addLibraryPath(temp.name)
    app = QApplication(argv)
    app.plugin_links = temp
    app.setStyle("Fusion")
    if sys.platform == "darwin":
        app.setFont(QFont("Helvetica Neue"))
    return app


def label(text="", name=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(name)
    widget.setWordWrap(True)
    widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return widget


def row(layout, *widgets):
    line = QHBoxLayout()
    for item in widgets:
        if item is None:
            line.addStretch()
        else:
            line.addWidget(item)
    layout.addLayout(line)
    return line


def validate_output(data, words, model):
    """Yanıt doğru cümleye, seçili kodlayıcılara ve üç tohuma ait olmalı."""
    expected = set(MODELS) if model == "ikisi" else {model}
    if (not isinstance(data, dict) or data.get("words") != words or data.get("seeds") != list(SEEDS)
            or not isinstance(data.get("results"), dict) or set(data["results"]) != expected):
        raise ValueError("Tahmin yanıtı cümle veya model seçimiyle eşleşmiyor.")
    for trials in data["results"].values():
        if not isinstance(trials, list) or len(trials) != len(SEEDS):
            raise ValueError("Eksik eğitim tekrarı.")
        for tags in trials:
            if (not isinstance(tags, list) or len(tags) != len(words)
                    or any(type(t) is not int or t not in (0, 1, 2) for t in tags)):
                raise ValueError("Sözcük etiketleri geçersiz.")
            to_spans(tags)
    return data


def card(words, name, trials, seed):
    tags = trials[SEEDS.index(seed)]
    spans = to_spans(tags)
    colors = ("#80F1D8", "#B7DDFF")
    pieces = list(map(escape, words))
    for i, (a, b) in enumerate(spans):
        pieces[a] = f'<b style="background-color:{colors[i % 2]}; color:#0B2C52">' + pieces[a]
        pieces[b-1] += "</b>"
    frame = QFrame()
    frame.setObjectName("card")
    panel = QVBoxLayout(frame)
    panel.setContentsMargins(18, 16, 18, 16)
    panel.setSpacing(14)
    panel.addWidget(label(MODELS[name], "name"))
    phrase = label(name="phrase")
    phrase.setTextFormat(Qt.RichText)
    phrase.setText(" ".join(pieces))
    panel.addWidget(phrase, 1)
    verdict = f"{len(spans)} vurgu öbeği" if spans else "Vurgu bulunamadı"
    panel.addWidget(label(f"{verdict}     •     Tekrarlar arası uyum   {trials.count(tags)}/3"))
    return frame


def bio_table(words, results, seed):
    table = QTableWidget(len(results), len(words))
    table.setHorizontalHeaderLabels(words)
    table.setVerticalHeaderLabels([MODELS[k] for k in results])
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.NoSelection)
    table.setFocusPolicy(Qt.NoFocus)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.horizontalHeader().setMinimumSectionSize(72)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.setMinimumHeight(65 + 44 * len(results))
    for i, trials in enumerate(results.values()):
        for j, tag in enumerate(trials[SEEDS.index(seed)]):
            cell = QTableWidgetItem("OBI"[tag])
            cell.setTextAlignment(Qt.AlignCenter)
            cell.setBackground(QColor(("#EFF5FB", "#80F1D8", "#C4F5EB")[tag]))
            cell.setForeground(QColor("#0B2C52"))
            table.setItem(i, j, cell)
    return table


class LiveWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Türkçe vurgu tespiti")
        self.resize(1140, 720)
        self.setMinimumSize(830, 540)
        self.setStyleSheet(STYLE)
        self.output = None
        self.proc = None
        self.archive = self.panel = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.cancel("Tahmin zaman aşımına uğradı. Yeniden deneyin."))
        close = QShortcut(QKeySequence.StandardKey.Close, self)
        close.setAutoRepeat(False)
        close.activated.connect(self.close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        title = label("Türkçe vurgu tespiti", "title")
        self.full = QPushButton("Tam ekran")
        self.full.clicked.connect(self.toggle_fullscreen)
        self.details = QPushButton("Ayrıntılı ekran")
        self.details.setCheckable(True)
        self.details.toggled.connect(self.show_options)
        row(layout, title, QLabel("H3   ·   BiGRU + CRF     "), self.full, self.details).setStretch(0, 1)
        self.options = QWidget()
        toolbar = QHBoxLayout(self.options)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.addWidget(label("Kayıtlı deneyler  ·  Salt okunur"), 1)
        self.review_btn = QPushButton("Veriyi incele")
        self.map_btn = QPushButton("Sözcük haritası")
        self.blind_btn = QPushButton("Kör test")
        for button in (self.review_btn, self.map_btn, self.blind_btn):
            toolbar.addWidget(button)
        self.review_btn.clicked.connect(lambda: self.open_panel(RecordsDialog))
        self.map_btn.clicked.connect(lambda: self.open_panel(MapDialog))
        self.blind_btn.clicked.connect(lambda: self.open_panel(RecordsDialog, reader=True))
        layout.addWidget(self.options)
        self.options.hide()
        self.mode = QComboBox()
        self.mode.addItems(["Sincap örneği", "Yeni cümle"])
        self.model = QComboBox()
        self.model.addItem("İki kodlayıcı", "ikisi")
        for key, name in MODELS.items():
            self.model.addItem(name, key)
        self.seed = QComboBox()
        for seed in SEEDS:
            self.seed.addItem(str(seed), seed)
        row(layout, self.mode, self.model, None, QLabel("Eğitim tohumu"), self.seed)
        self.hint = label()
        layout.addWidget(self.hint)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Türkçe bir cümle yazın…")
        self.go = QPushButton("Vurguyu bul")
        self.go.setObjectName("run")
        row(layout, self.input, self.go).setStretch(0, 1)
        self.info = label()
        layout.addWidget(self.info)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(label("Uyum, seçili tahminle bütün sözcüklerde eşleşen tekrar sayısıdır. "
                               "Üç tekrarın uzlaşması doğruluk garantisi vermez."))
        self.go.clicked.connect(self.run)
        self.input.returnPressed.connect(self.run)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.input.textChanged.connect(self.invalidate)
        self.model.currentIndexChanged.connect(self.invalidate)
        self.seed.currentIndexChanged.connect(self.render)
        self.change_mode()

    def show_options(self, enabled):
        self.options.setVisible(enabled)
        self.details.setText("Canlı demo" if enabled else "Ayrıntılı ekran")

    def open_panel(self, factory, **options):
        if self.panel is not None and self.panel.isVisible():
            self.panel.raise_()
            self.panel.activateWindow()
            return
        try:
            if self.archive is None:
                self.archive = Archive()
            panel = factory(self, self.archive, **options)
        except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError) as exc:
            QMessageBox.warning(self, "Kayıtlar açılamadı", f"Deney dosyalarını kontrol edin. {exc}")
            return
        self.panel = panel
        panel.resize(panel.size().boundedTo(self.size()))
        panel.setWindowModality(Qt.WindowModal)
        panel.setAttribute(Qt.WA_DeleteOnClose)

        def release(*_):
            # Eski pencere silinmeden aynı panel yeniden açılmış olabilir.
            if self.panel is panel:
                self.panel = None

        panel.destroyed.connect(release)
        panel.show()
        panel.activateWindow()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange and hasattr(self, "full"):
            self.full.setText("Pencereye dön" if self.isFullScreen() else "Tam ekran")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F11 or (event.key() == Qt.Key_Escape and self.isFullScreen()):
            if not event.isAutoRepeat():
                self.toggle_fullscreen()
            event.accept()
        else:
            super().keyPressEvent(event)

    def change_mode(self):
        saved = self.mode.currentIndex() == 0
        self.input.setReadOnly(saved)
        self.input.setText(SAMPLE if saved else "")
        self.hint.setText("Kayıtlı sözcük vektörleriyle üç H3 başlığı çalışır. Kodlayıcı indirmeye gerek yok."
                          if saved else "Yerel kodlayıcı gerekir. Özgün yazım korunur, Java ile normalleştirme yapılmaz.")
        self.input.setFocus()
        self.invalidate()

    def invalidate(self):
        self.output = None
        ready = bool(self.input.text().strip())
        self.go.setEnabled(self.proc is not None or ready)
        self.info.setText("Tahmin için Enter’a veya Vurguyu bul düğmesine basın." if ready
                          else "Karşılaştırmak için önce bir cümle yazın.")
        self.render()

    def render(self):
        body = QWidget()
        stack = QVBoxLayout(body)
        stack.setContentsMargins(0, 0, 0, 0)
        if self.output:
            words, results = self.output["words"], self.output["results"]
            seed = self.seed.currentData()
            panels = row(stack, *(card(words, k, v, seed) for k, v in results.items()))
            for i in range(len(results)):
                panels.setStretch(i, 1)
            stack.setStretch(0, 1)
            stack.addWidget(label("Sözcük etiketleri      B  başlangıç       I  devam       O  vurgu dışı", "name"))
            stack.addWidget(bio_table(words, results, seed))
        else:
            stack.addStretch()
            stack.addWidget(label(self.input.text() or "Bir cümle girin.", "phrase"))
            stack.addStretch()
        self.scroll.setWidget(body)

    def busy(self, active):
        for w in (self.mode, self.model, self.input, self.details, self.options):
            w.setEnabled(not active)
        self.go.setText("İptal et" if active else "Vurguyu bul")
        self.go.setEnabled(active or bool(self.input.text().strip()))
        if active:
            self.timer.start(180000)
        else:
            self.timer.stop()

    def run(self):
        if self.proc is not None:
            self.cancel()
            return
        sentence = self.input.text().strip()
        if not sentence:
            self.info.setText("Önce bir cümle girin.")
            return
        self.output = None
        self.render()
        self.busy(True)
        self.info.setText("Üç eğitim tekrarı değerlendiriliyor…")
        p = self.proc = QProcess(self)
        p.finished.connect(lambda *_: self.finish(p))
        p.errorOccurred.connect(lambda *_: self.finish(p, failed=True))
        args = ["-B", "-X", "utf8", str(Path(__file__).with_name("tahmin.py").resolve()),
                "--model", self.model.currentData(), "--json"]
        if self.mode.currentIndex():
            args.extend(["--", sentence])
        p.start(sys.executable, args)

    def finish(self, p, failed=False):
        if self.proc is not p:
            return
        if failed or p.exitStatus() != QProcess.NormalExit or p.exitCode():
            detail = bytes(p.readAllStandardError()).decode("utf8", "replace").strip()
            self.cancel(detail.splitlines()[-1][:300] if detail else "Tahmin işlemi durdu. " + p.errorString())
            return
        self.proc = None
        self.busy(False)
        try:
            data = json.loads(bytes(p.readAllStandardOutput()))
            self.output = validate_output(data, self.input.text().split(), self.model.currentData())
            self.info.setText("Başlangıcı ve bitişi karşılaştırın. Tohumu değiştirerek diğer tekrarları görebilirsiniz.")
            self.render()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self.output = None
            self.info.setText(str(exc))
        p.deleteLater()

    def cancel(self, message="Tahmin iptal edildi."):
        p, self.proc = self.proc, None
        if p is not None:
            if p.state() != QProcess.NotRunning:
                p.kill()
                p.waitForFinished(1500)
            p.deleteLater()
            self.busy(False)
            self.info.setText(message)

    def closeEvent(self, event):
        if self.panel is not None and self.panel.isVisible() and not self.panel.close():
            event.ignore()
            return
        self.cancel()
        event.accept()


if __name__ == "__main__":
    app = create_app(sys.argv)
    window = LiveWindow()
    window.show()
    sys.exit(app.exec())
