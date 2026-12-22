"""Doğal vurgu H0–H8 başlıkları. Sözcük düzeyinde O=0, B=1, I=2."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _lengths(mask):
    """Her satırda en az bir gerçek sözcük ve yalnız sağda dolgu olmalı."""
    if mask.ndim != 2 or not mask.shape[1] or not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Boş cümle veya aralıklı sözcük maskesi.")
    return mask.sum(1)


def _scores(emissions, crf):
    # İlk konumda I ve O → I hiçbir yolda bulunamaz. Satır önceki etikettir.
    start = emissions.new_tensor([0., 0., -torch.inf])
    edge = emissions.new_zeros(3, 3)
    edge[0, 2] = -torch.inf
    if crf is None:
        return start, edge, emissions.new_zeros(3)
    return start + crf.start_transitions, edge + crf.transitions, crf.end_transitions


@torch.no_grad()
def _viterbi(emissions, mask, crf):
    """[B,W,3] emisyonlardan her sözcük için en iyi geçerli BIO yolunu bul."""
    mask = mask.bool()
    lengths = _lengths(mask)
    start, edge, end = _scores(emissions, crf)
    scores = emissions[:, 0] + start
    history = []
    for t in range(1, mask.shape[1]):
        best, prev = (scores.unsqueeze(2) + edge).max(1)
        scores = torch.where(mask[:, t, None], best + emissions[:, t], scores)
        history.append(prev)
    tag = (scores + end).argmax(1)
    path = [tag]
    for t in range(len(history), 0, -1):
        prev = history[t - 1].gather(1, tag[:, None]).flatten()
        tag = torch.where(mask[:, t], prev, tag)
        path.append(tag)
    labels = torch.stack(path[::-1], dim=1).tolist()
    return [row[:n] for row, n in zip(labels, lengths.tolist())]


class BioCRF(nn.Module):
    """torchcrf ile aynı puan yönü ve indirgeme seçenekleri, sabit BIO kısıtları."""
    batch_first = True

    def __init__(self):
        super().__init__()
        self.start_transitions = nn.Parameter(torch.zeros(3))
        self.transitions = nn.Parameter(torch.zeros(3, 3))
        self.end_transitions = nn.Parameter(torch.zeros(3))

    def forward(self, emissions, tags, mask=None, reduction="sum"):
        mask = torch.ones_like(tags, dtype=torch.bool) if mask is None else mask.bool()
        lengths = _lengths(mask)
        start, edge, end = _scores(emissions, self)
        y = tags.masked_fill(~mask, 0)
        if (y[:, 0] == 2).any() or ((y[:, :-1] == 0) & (y[:, 1:] == 2)).any():
            raise ValueError("BIO hedefi I ile başlayamaz ve O etiketinden sonra I gelemez.")
        last = y.gather(1, (lengths - 1).unsqueeze(1)).flatten()
        gold = start[y[:, 0]] + end[last]
        gold = gold + emissions.gather(2, y.unsqueeze(2)).squeeze(2).masked_fill(~mask, 0).sum(1)
        gold = gold + edge[y[:, :-1], y[:, 1:]].masked_fill(~mask[:, 1:], 0).sum(1)
        alpha = emissions[:, 0] + start
        for t in range(1, mask.shape[1]):
            step = (alpha.unsqueeze(2) + edge).logsumexp(1) + emissions[:, t]
            alpha = torch.where(mask[:, t, None], step, alpha)
        ll = gold - (alpha + end).logsumexp(1)
        if reduction == "token_mean":
            return ll.sum() / lengths.sum()
        if reduction == "sum":
            return ll.sum()
        if reduction == "mean":
            return ll.mean()
        if reduction == "none":
            return ll
        raise ValueError(f"Bilinmeyen CRF indirgemesi {reduction}")

    def decode(self, emissions, mask=None):
        if mask is None:
            mask = torch.ones_like(emissions[..., 0], dtype=torch.bool)
        return _viterbi(emissions, mask, self)


class Head(nn.Module):
    """[B,W,D] → [B,W,256] → [B,W,3]. Kodlayıcı ağırlıkları bu modüle girmez."""
    def __init__(self, dim: int, head: str):
        super().__init__()
        if head not in {f"H{i}" for i in range(9)}:
            raise ValueError(f"Bilinmeyen başlık {head}")
        self.head = head
        self.proj = nn.Linear(dim, 256)
        self.dropout = nn.Dropout(0.2)
        self.rnn = None
        if head in ("H3", "H5", "H7"):
            self.rnn = nn.GRU(256, 128, batch_first=True, bidirectional=True)
        elif head in ("H4", "H6", "H8"):
            self.rnn = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(256, 3)
        self.crf = None if head in ("H0", "H7", "H8") else BioCRF()
        self.scl = nn.Linear(256, 128) if head in ("H2", "H5", "H6") else None

    def forward(self, x, mask):
        if x.ndim != 3 or x.shape[:2] != mask.shape:
            raise ValueError("Sözcük vektörleri ve maske hizalanamadı.")
        lengths = _lengths(mask.bool())
        h = self.dropout(self.proj(x))
        if self.rnn is not None:
            # Paketleme, geri yöndeki durumun sağ dolgudan etkilenmesini önler.
            seq = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            seq, _ = self.rnn(seq)
            h, _ = pad_packed_sequence(seq, batch_first=True, total_length=x.shape[1])
        return self.classifier(h), h

    def decode(self, emissions, mask):
        return _viterbi(emissions, mask, self.crf)

    def scl_loss(self, hidden, y, mask):
        """Pozitif eşi olan konumların ortalama kaybı ve örneklenen O/B/I sayıları."""
        if self.scl is None:
            return hidden.new_zeros(()), [0, 0, 0]
        indices = []
        for tag in range(3):
            ids = (mask.bool() & (y == tag)).flatten().nonzero().flatten()
            if ids.numel() > 64:
                ids = ids[torch.randperm(ids.numel(), device=ids.device)[:64]]
            indices.append(ids)
        counts = [ids.numel() for ids in indices]
        if max(counts) < 2:
            return hidden.sum() * 0., counts
        idx = torch.cat(indices)
        labels = y.flatten()[idx]
        z = F.normalize(self.scl(hidden.flatten(0, 1)[idx]), dim=1)
        sim = (z @ z.T) / 0.1
        diag = torch.eye(len(idx), dtype=torch.bool, device=sim.device)
        positive = labels[:, None].eq(labels[None, :]) & ~diag
        log_p = F.log_softmax(sim.masked_fill(diag, -torch.inf), dim=1)
        n = positive.sum(1)
        valid = n > 0
        loss = -log_p.masked_fill(~positive, 0).sum(1)
        return (loss[valid] / n[valid]).mean(), counts
