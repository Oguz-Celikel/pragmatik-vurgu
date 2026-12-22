"""Ana paketle çalışan veri ayrımı, girdi, hedef ve deney planı denetimleri."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dogal_egitim_baslik import BioCRF
from egit import jobs
from hedef import supervised_loss, training_targets
from islemler import inputs, tensors
from veri import INFO, check_groups, load, read_rows, split


class VeriTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_rows()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_plan(self):
        """54 ana, 36 kontrol, 30 ek ve 30 çapraz doğrulama koşusu."""
        modes = ("raw", "title", "edat", "raw_title", "raw_edat", "individual",
                 "n25", "n50", "n75", "plateau", "focal", *(f"fold{i}" for i in range(5)))
        expected = {(model, head, seed, mode)
                    for model in ("berturk", "bilge") for seed in (42, 43, 44)
                    for mode in ("main", *modes)
                    for head in ([f"H{i}" for i in range(9)] if mode == "main" else ["H3"])}
        plan = list(jobs())
        self.assertEqual(len(plan), 150)
        self.assertEqual(set(plan), expected)

    def test_onay_ve_gruplar(self):
        # Cümle, grup, tekil onay, toplu onay ve birden fazla vurgulu cümle.
        expected = {"train": (8015, 1118, 2867, 5148, 1902),
                    "dev": (324, 15, 3, 321, 125),
                    "test": (354, 15, 4, 350, 124),
                    "okur": (120, 24, 120, 0, 27),
                    "ood": (200, 200, 0, 200, 32)}
        seen = set()
        for part, rows in self.data.items():
            groups = {r["group"] for r in rows}
            self.assertTrue(groups.isdisjoint(seen))
            seen.update(groups)
            self.assertTrue(all(r["annotation_status"] == "approved" for r in rows))
            modes = Counter(r["approval_mode"] for r in rows)
            multi = sum(r["label_ids"].count(1) > 1 for r in rows)
            self.assertEqual((len(rows), len(groups), modes["individual"], modes["bulk"], multi),
                             expected[part], part)
        self.assertEqual(Counter(r["source"] for r in self.data["ood"]),
                         {"Tweet": 100, "Ürün yorumu": 100})
        with self.assertRaises(ValueError):
            check_groups({"train": self.data["train"], "test": self.data["train"][:1]})

    def test_vektor_araliklari(self):
        """Ortak konumlu ham/standart biçimleri bir kez say. Kalan aralıklar ayrık olmalı."""
        all_rows = [r for rows in self.data.values() for r in rows]
        self.assertEqual(len({r["id"] for r in all_rows}), len(all_rows))
        intervals = sorted((start, start + r["length"]) for r in all_rows
                           for start in {r["start"], r["raw_start"]})
        end = 0
        for a, b in intervals:
            self.assertEqual(a, end)
            end = b
        self.assertEqual(end, INFO["rows"])

    def test_bes_kat(self):
        """Yeniden incelenen 100 kayıt hep eğitimde, diğer tekil kayıtlar birer kez testte."""
        single = split(self.data, "individual")["train"]
        eligible = {r["id"] for r in single}
        pinned = {r["id"] for r in single if r["fold"] == -1}
        self.assertEqual((len(eligible), len(pinned)), (2867, 100))
        seen = {"dev": Counter(), "test": Counter()}
        for k in range(5):
            fold = split(self.data, f"fold{k}")
            groups = set()
            ids = []
            for part, rows in fold.items():
                self.assertTrue(all(r["partition"] == part for r in rows))
                current = {r["group"] for r in rows}
                self.assertTrue(current.isdisjoint(groups))
                groups.update(current)
                ids.extend(r["id"] for r in rows)
                if part == "train":
                    self.assertTrue(pinned <= {r["id"] for r in rows})
                else:
                    seen[part].update(r["id"] for r in rows)
            self.assertEqual(Counter(ids), Counter(eligible))
        for counts in seen.values():
            self.assertEqual(counts, Counter(eligible - pinned))

    def test_veri_miktari(self):
        previous = set()
        for mode, n in (("n25", 1940), ("n50", 3873), ("n75", 6103), ("main", 8015)):
            rows = split(self.data, mode)
            ids = {r["id"] for r in rows["train"]}
            self.assertEqual(len(ids), n)
            self.assertTrue(previous < ids)
            previous = ids
            groups = {r["group"] for r in rows["train"]}
            self.assertTrue(all(r["id"] in ids for r in self.data["train"] if r["group"] in groups))
            self.assertEqual(rows["dev"], self.data["dev"])

    def test_mini_girdiler_etiketten_bagimsiz(self):
        for encoder, dim in (("berturk", 768), ("bilge", 2048)):
            with self.subTest(encoder=encoder):
                data, matrix = load(encoder)
                self.assertEqual({k: len(v) for k, v in data.items()}, {"train": 24, "dev": 6})
                rows = data["train"]
                ids = list(range(len(rows)))
                x, y, mask = tensors(inputs(rows, matrix), ids)
                self.assertEqual(x.shape, (24, max(r["length"] for r in rows), dim))
                expected, valid = training_targets(rows)
                self.assertTrue(torch.equal(y, expected) and torch.equal(mask, valid))
                self.assertTrue(torch.equal(x[mask], matrix[:int(mask.sum())]))
                self.assertTrue(torch.isfinite(x).all())
                # Aynı konumlara farklı, geçerli BIO hedefleri verildiğinde girdi değişmemeli.
                altered = [dict(r, label_ids=[1] * r["length"], title_spans=[],
                                postposition_spans=[]) for r in rows]
                other_x, other_y, other_mask = tensors(inputs(altered, matrix), ids)
                self.assertFalse(torch.equal(y, other_y))
                self.assertTrue(torch.equal(x, other_x) and torch.equal(mask, other_mask))

    def test_ham_ve_standart_konum(self):
        matrix = torch.arange(12).reshape(4, 3)
        rows = [dict(start=0, raw_start=2, length=2, label_ids=[1, 0])]
        x, y = inputs(rows, matrix)
        raw_x, raw_y = inputs(rows, matrix, normalize=False)
        self.assertTrue(torch.equal(x[0], matrix[:2]) and torch.equal(raw_x[0], matrix[2:]))
        self.assertTrue(torch.equal(y[0], raw_y[0]))

    def test_yabanci_ve_gecersiz_hedefler(self):
        row = self.data["train"][0]
        for edit in ({"partition": "test"}, {"partition": "dev"}, {"partition": "okur"},
                     {"partition": "ood"}, {"annotation_status": "pending"},
                     {"label_ids": [2] * row["length"]}, {"label_ids": [0] * row["length"]}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                training_targets([row, dict(row, **edit)])

    def test_yardimci_kayip(self):
        rows = [dict(partition="train", annotation_status="approved",
                     length=3, label_ids=[1, 2, 0], title_spans=[[0, 2]]),
                dict(partition="train", annotation_status="approved",
                     length=2, label_ids=[1, 2], postposition_spans=[[0, 2]])]
        logits = torch.zeros(2, 3, 3)
        y, mask = training_targets(rows)
        for crf in (None, BioCRF()):
            with self.subTest(crf=crf is not None):
                base = (torch.nn.functional.cross_entropy(logits[mask], y[mask]) if crf is None
                        else -crf(logits, y, mask=mask, reduction="token_mean"))
                off = supervised_loss(logits, rows, crf=crf, title_weight=0, postposition_weight=0)
                torch.testing.assert_close(off, base)
                on = supervised_loss(logits, rows, crf=crf)
                torch.testing.assert_close(on, base + 0.2 * torch.tensor(3.).log())


if __name__ == "__main__":
    unittest.main()
