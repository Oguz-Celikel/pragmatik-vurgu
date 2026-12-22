"""Qt demosunu ekransız ortamda ve ağ bağlantısı olmadan sına."""
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import demo
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    raise unittest.SkipTest("Qt testleri için requirements-demo.txt gerekir.") from exc


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = demo.QApplication.instance() or demo.create_app([])

    def setUp(self):
        self.w = demo.LiveWindow()
        self.w.show()
        self.flush()

    def tearDown(self):
        self.w.close()
        self.w.deleteLater()
        self.flush()

    def flush(self):
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def wait_finished(self):
        end = time.monotonic() + 45
        while self.w.proc is not None and time.monotonic() < end:
            QTest.qWait(15)
        self.assertIsNone(self.w.proc, self.w.info.text())
        self.assertFalse(self.w.timer.isActive())

    def test_fullscreen_and_keyboard(self):
        w = self.w
        w.full.click()
        self.flush()
        self.assertTrue(w.isFullScreen())
        self.assertEqual(w.full.text(), "Pencereye dön")
        QTest.keyClick(w.input, Qt.Key_Escape)
        self.flush()
        self.assertFalse(w.isFullScreen())
        QTest.keyClick(w.input, Qt.Key_F11)
        self.assertTrue(w.isFullScreen())
        w.showNormal()
        self.flush()
        self.assertEqual(w.full.text(), "Tam ekran")

    def test_empty_input_and_cancellation(self):
        w = self.w
        w.mode.setCurrentIndex(1)
        w.input.setText("  ")
        self.assertFalse(w.go.isEnabled())
        w.input.setText("Kuş eski taş köprüye kondu.")
        self.assertTrue(w.go.isEnabled())
        w.mode.setCurrentIndex(0)
        w.go.click()
        self.assertTrue(w.timer.isActive())
        w.go.click()
        self.wait_finished()
        self.assertIsNone(w.output)
        self.assertTrue(w.input.isEnabled())
        self.assertIn("iptal", w.info.text())

    def test_failed_start_retry_and_squirrel(self):
        w = self.w
        with patch.object(sys, "executable", str(Path(__file__).with_name("eksik-python"))):
            w.go.click()
            self.wait_finished()
        self.assertIsNone(w.output)
        self.assertTrue(w.go.isEnabled() and w.mode.isEnabled())
        w.go.click()
        self.wait_finished()
        self.assertIsNotNone(w.output, w.info.text())
        self.assertEqual(w.output["words"], demo.SAMPLE.split())
        results = w.output["results"]
        self.assertEqual(set(results), set(demo.MODELS))
        self.assertEqual([trials.count(trials[0]) for trials in results.values()], [3, 2])
        w.seed.setCurrentIndex(1)
        self.assertIsNone(w.proc)
        self.assertIs(w.output["results"], results)

    def test_invalid_output(self):
        for trials in ([], [[0]] * 2, [[2]] * 3, [[False]] * 3, [[0, 1]] * 3):
            with self.subTest(trials=trials), self.assertRaises(ValueError):
                demo.validate_output(dict(words=["Kuş"], seeds=list(demo.SEEDS),
                                          results={"berturk": trials}), ["Kuş"], "berturk")

    def test_close_panels_and_return_to_live_result(self):
        w = self.w
        w.go.click()
        self.wait_finished()
        result = w.output
        self.assertIsNotNone(result)
        w.details.click()
        for button in (w.review_btn, w.map_btn, w.blind_btn):
            for method in ("button", "escape", "shortcut", "window"):
                with self.subTest(panel=button.text(), method=method):
                    button.click()
                    self.flush()
                    panel = w.panel
                    self.assertIs(self.app.activeModalWidget(), panel)
                    self.assertTrue(panel.close_btn.isVisible())
                    focus = panel.focusWidget() or panel
                    if method == "button":
                        QTest.mouseClick(panel.close_btn, Qt.LeftButton)
                    elif method == "escape":
                        QTest.keyClick(focus, Qt.Key_Escape)
                    elif method == "shortcut":
                        QTest.keySequence(focus, QKeySequence("Ctrl+W"))
                    else:
                        self.assertTrue(panel.close())
                    self.flush()
                    self.assertIsNone(self.app.activeModalWidget())
                    self.assertIsNone(w.panel)
                    self.assertTrue(w.isVisible())
        w.details.click()
        self.assertIs(w.output, result)
        self.assertEqual(w.input.text(), demo.SAMPLE)

    def test_reopen_before_deferred_delete(self):
        w = self.w
        w.details.click()
        w.map_btn.click()
        old = w.panel
        w.open_panel(demo.MapDialog)
        self.assertIs(w.panel, old)
        old.close()
        w.open_panel(demo.MapDialog)
        self.flush()
        self.assertIsNotNone(w.panel)
        self.assertIsNot(w.panel, old)
        w.close()
        self.flush()
        self.assertIsNone(w.panel)

    def test_record_filters_and_boundaries(self):
        w = self.w
        w.details.click()
        w.review_btn.click()
        panel = w.panel
        self.assertEqual(panel.number.maximum(), 354)
        self.assertEqual(panel.table.rowCount(), 3)
        panel.next.click()
        self.assertEqual(panel.number.value(), 2)
        panel.prev.click()
        self.assertEqual(panel.number.value(), 1)
        panel.part.setCurrentIndex(panel.part.findData("train"))
        self.assertEqual(panel.number.maximum(), 8015)
        self.assertEqual(panel.table.rowCount(), 1)
        self.assertFalse(panel.head.isEnabled())
        panel.search.setText("yok")
        self.assertFalse(panel.next.isEnabled())
        self.assertEqual(panel.table.rowCount(), 0)
        panel.search.clear()
        panel.part.setCurrentIndex(panel.part.findData("ood"))
        panel.source.setCurrentIndex(panel.source.findData("Tweet"))
        self.assertEqual(panel.number.maximum(), 100)
        panel.head.setCurrentIndex(8)
        panel.seed.setCurrentIndex(2)
        pred = w.archive.predictions[panel.filtered[0]["id"]]["bilge_H8_44"]
        self.assertEqual("".join(panel.table.item(2, i).text() for i in range(len(pred))), pred)

    def test_reader_scores_and_multiple_emphasis(self):
        self.w.details.click()
        self.w.blind_btn.click()
        panel = self.w.panel
        self.assertEqual(panel.number.maximum(), 120)
        self.assertEqual(panel.source.count(), 25)
        self.assertIn("%59,73", panel.scores.text())
        self.assertIn("%64,24", panel.scores.text())
        self.assertIn("%64,21", panel.scores.text())
        self.assertIn("%60,53", panel.scores.text())
        panel.count.setCurrentIndex(2)
        self.assertEqual(panel.number.maximum(), 27)
        panel.seed.setCurrentIndex(1)
        self.assertIn("Tohum 43", panel.scores.text())
        self.assertIn("%64,21", panel.scores.text())

    def test_map_linked_selection_and_layer(self):
        self.w.details.click()
        self.w.map_btn.click()
        self.flush()
        panel = self.w.panel
        self.assertIn("1 / 459", panel.detail.text())
        panel.layer.setCurrentIndex(panel.layer.findData("kodlayici"))
        canvas, _ = panel.graphs["berturk"]
        QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.project()[18].toPoint())
        self.assertNotEqual(panel.choose.currentIndex(), 0)
        self.assertEqual(panel.graphs["bilge"][0].selected, panel.choose.currentIndex())
        panel.choose.setCurrentIndex(458)
        self.assertEqual(canvas.selected, 458)
        self.assertEqual(canvas.layer, "kodlayici")

    def test_missing_records_do_not_block_retry(self):
        self.w.details.click()
        with patch.object(demo, "Archive", side_effect=ValueError("Eksik veri")), \
                patch.object(demo.QMessageBox, "warning") as warning:
            self.w.review_btn.click()
            warning.assert_called_once()
        self.assertIsNone(self.w.panel)
        self.w.review_btn.click()
        self.assertTrue(self.w.panel.isVisible())
