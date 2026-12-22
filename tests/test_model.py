"""Kodlayıcı indirmeden çalışan başlık, CRF, SCL ve sincap örneği testleri."""
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bio import to_spans
from dogal_egitim_baslik import BioCRF, Head
from tahmin import predict


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_h3_parameter_counts(self):
        for dim, expected in ((768, 494098), (2048, 821778)):
            head = Head(dim, "H3")
            self.assertEqual(sum(p.numel() for p in head.parameters() if p.requires_grad), expected)

    def test_heads_forward_backward(self):
        """Dolgu sözcüklerini kayıptan ve tahminlerden dışarıda tut."""
        mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        tags = torch.tensor([[0, 1, 2, 0], [1, 2, -100, -100]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.randn(2, 4, 768)
            for i in range(9):
                with self.subTest(head=i):
                    head = Head(768, f"H{i}")
                    emissions, hidden = head(x, mask)
                    self.assertEqual(emissions.shape, (2, 4, 3))
                    self.assertEqual(hidden.shape, (2, 4, 256))
                    scl, counts = head.scl_loss(hidden, tags, mask)
                    self.assertEqual(counts, [2, 2, 2] if i in (2, 5, 6) else [0, 0, 0])
                    if i in (0, 7, 8):
                        self.assertIsNone(head.crf)
                        base = F.cross_entropy(emissions[mask], tags[mask])
                    else:
                        base = -head.crf(emissions, tags, mask, reduction="token_mean")
                    loss = base + 0.1 * scl
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for name, param in head.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                    decoded = head.decode(emissions, mask)
                    self.assertEqual(list(map(len, decoded)), [4, 2])
                    for seq in decoded:
                        to_spans(seq)  # Geçersiz BIO geçişinde hata verir.

    def test_scl_without_a_positive_pair(self):
        head = Head(768, "H5")
        hidden = torch.randn(1, 3, 256, requires_grad=True)
        tags = torch.tensor([[0, 1, 2]])
        loss, counts = head.scl_loss(hidden, tags, torch.ones_like(tags, dtype=torch.bool))
        self.assertEqual(counts, [1, 1, 1])
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))

    def test_crf_against_exhaustive_search(self):
        """Üç sözcük için tüm yasal yolları bağımsız hesapla, Viterbi ve log olasılığı doğrula."""
        crf = BioCRF().double()
        with torch.no_grad():
            crf.start_transitions.copy_(torch.tensor([0.3, -0.1, 10.0]))
            crf.end_transitions.copy_(torch.tensor([-0.5, 0.1, 0.2]))
            crf.transitions.copy_(torch.tensor([[0.2, -0.3, 9.0], [0.5, -0.1, 0.4],
                                                [-0.8, 0.3, 0.1]]))
            e = torch.tensor([[2.0, 0.4, 8.0], [0.1, 0.3, 1.0],
                              [-0.1, 0.6, 2.7]], dtype=torch.float64)
            scores = {}
            for path in product(range(3), repeat=3):
                if path[0] == 2 or (0, 2) in zip(path, path[1:]):
                    continue
                scores[path] = (crf.start_transitions[path[0]] + crf.end_transitions[path[-1]]
                                + sum(e[t, y] for t, y in enumerate(path))
                                + sum(crf.transitions[a, b] for a, b in zip(path, path[1:])))
            best = max(scores, key=scores.get)
            self.assertEqual(crf.decode(e[None]), [list(best)])
            gold = (1, 2, 0)
            expected = scores[gold] - torch.logsumexp(torch.stack(list(scores.values())), dim=0)
            torch.testing.assert_close(crf(e[None], torch.tensor([gold])), expected)

    def test_invalid_bio_and_masks(self):
        self.assertEqual(to_spans([1, 1, 2]), [[0, 1], [1, 3]])
        crf = BioCRF()
        e = torch.zeros(1, 3, 3)
        for y in ([2, 0, 0], [1, 0, 2]):
            with self.assertRaises(ValueError):
                crf(e, torch.tensor([y]))
            with self.assertRaises(ValueError):
                to_spans(y)
        for m in ([False, False, False], [True, False, True]):
            with self.assertRaises(ValueError):
                crf.decode(e, torch.tensor([m]))

    def test_offline_example_all_six_heads(self):
        """Beklentiler üç tohum için kaydedilmiş özgün demo tahminleridir."""
        with patch("kodlayici.load_encoder", side_effect=AssertionError("Kodlayıcı çağrıldı")):
            output = predict()
        self.assertTrue(output["saved"])
        self.assertEqual(tuple(output["seeds"]), (42, 43, 44))
        self.assertEqual(output["words"], "Küçük sincap bahçedeki mor şemsiyeyi sakladı.".split())
        self.assertEqual(output["results"], {
            "berturk": [[0, 0, 1, 2, 2, 0]] * 3,
            "bilge": [[0, 0, 0, 1, 2, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 2, 0]],
        })

    def test_invalid_live_inputs_before_loading(self):
        with patch("kodlayici.load_encoder") as load:
            for text in ("", "!!!", "ev " * 161, "a" * 2401):
                with self.assertRaises(ValueError):
                    predict(text, "berturk")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
