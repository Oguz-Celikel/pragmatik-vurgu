"""19 Aralık deneyinin altı H3 başlığı ve çevrimdışı örneği."""
import json

import torch

from dogal_egitim_baslik import Head
from kodlayici import BASE, DIMS, sha

MANIFEST = json.loads((BASE / "deney" / "agirliklar.json").read_bytes())


def _load(filename):
    path = BASE / "agirliklar" / filename
    if sha(path) != MANIFEST[filename]:
        raise ValueError(f"Ağırlık dosyası doğrulanamadı: {filename}")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_head(encoder, seed):
    if encoder not in DIMS or seed not in (42, 43, 44):
        raise ValueError("Kodlayıcı veya tohum geçersiz.")
    model = Head(DIMS[encoder], "H3")
    model.load_state_dict(_load(f"{encoder}_H3_{seed}.pt"), strict=True)
    return model.requires_grad_(False).eval()


def example(encoder):
    text = "Küçük sincap bahçedeki mor şemsiyeyi sakladı."
    x = _load("sincap.pt")[encoder]
    if x.shape != (len(text.split()), DIMS[encoder]):
        raise ValueError("Sincap örneği ile vektörler hizalı değil.")
    return text, x
