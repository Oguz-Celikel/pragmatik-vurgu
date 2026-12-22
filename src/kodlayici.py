"""Sabit BERTurk ve Bilge-embedding-1B. Ağ erişimi yalnız --indir ile yapılır."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[1]
DIMS = {"berturk": 768, "bilge": 2048}
MODELS = json.loads((BASE / "deney" / "kodlayicilar.json").read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_path(name):
    store = Path(os.environ.get("VURGU_MODELLER", BASE / "assets"))
    return store / ("berturk" if name == "berturk" else "bilge_embedding_1b")


def verify(name):
    info = MODELS[name]
    path = model_path(name)
    for filename, expected in info["files"].items():
        file = path / filename
        if not file.is_file():
            raise FileNotFoundError(
                f"{name} için {filename} eksik. python src/kodlayici.py --indir {name}"
            )
        if sha(file) != expected:
            raise ValueError(f"Kaydedilen model sürümüyle uyuşmuyor: {file.name}")
    if name == "bilge" and {p.name for p in path.glob("*.py")} != {"modeling_llama_bidirect.py"}:
        raise ValueError("Bilge dizininde beklenmeyen bir Python modülü var.")
    return path


def download(name):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    info = MODELS[name]
    try:
        snapshot_download(
            info["encoder"], revision=info["revision"], local_dir=model_path(name),
            allow_patterns=[*info["files"], "README.md", "LICENSE", "NOTICE", "TRADEMARK.md"],
            max_workers=2,
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            f"https://huggingface.co/{info['encoder']} erişimini kontrol edin. "
            "Kendi hesabınızla hf auth login çalıştırın."
        ) from exc
    verify(name)


def load_encoder(name, device="cpu"):
    """Yalnız yerel, dosya özetleri doğrulanmış modelin son katmanını kullanır."""
    path = verify(name)
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Sözcük eşlemesi için hızlı tokenizer gerekiyor.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if name == "bilge" and device == "mps" else torch.float32
    # Bilge, depodaki sabit sürümün doğrulanan çift yönlü Llama tanımını kullanır.
    model = AutoModel.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=dtype,
        trust_remote_code=(name == "bilge"),
    )
    if model.config.hidden_size != DIMS[name]:
        raise ValueError("Kodlayıcının çıkış boyutu hatalı.")
    return model.requires_grad_(False).eval().to(device), tokenizer


def positions(words, offsets, attention, special):
    """Her gerçek parçanın yalnız bir sözcüğü kesmesini zorunlu tut."""
    out=[[] for _ in words]
    text=' '.join(words)
    indexes=[i for i,w in enumerate(words) for _ in range(len(w)+1)]
    for j,((a,b),ok,skip) in enumerate(zip(offsets, attention, special, strict=True)):
        if not ok or skip: continue
        while a<b and text[a].isspace(): a+=1
        while b>a and text[b-1].isspace(): b-=1
        if b<=a: continue
        if indexes[a]!=indexes[b-1]:
            raise ValueError(f'İki sözcüğü kesen parça {text[a:b]!r} {text!r}')
        out[indexes[a]].append(j)
    if not all(out):
        raise ValueError(f'Sözcük kaybı {words!r} {out!r}')
    return out


@torch.inference_mode()
def encode_batch(net, tok, docs, device):
    tokens = tok([" ".join(w) for w in docs], padding=True, truncation=False, return_tensors="pt",
                 return_offsets_mapping=True, return_special_tokens_mask=True)
    ids, att = tokens["input_ids"], tokens["attention_mask"]
    # Her iki kodlayıcıda da aynı karşılaştırma sınırı. Uzun girdileri kesme.
    if ids.shape[1] > min(512, net.config.max_position_embeddings):
        raise ValueError("Cümle 512 alt parçayı aşıyor. Daha kısa bir cümle yaz.")
    groups = [positions(w, o, a, s) for w, o, a, s in zip(
        docs, tokens["offset_mapping"].tolist(), att.tolist(), tokens["special_tokens_mask"].tolist(),
        strict=True)]
    h = net(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state.to("cpu", torch.float32)
    if not torch.isfinite(h).all():
        raise ValueError("Kodlayıcı geçerli sözcük vektörleri üretemedi.")
    return [torch.stack([h[i, group].mean(0) for group in gs]) for i, gs in enumerate(groups)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--indir", choices=DIMS)
    group.add_argument("--kontrol", choices=DIMS)
    args = parser.parse_args()
    if args.indir:
        download(args.indir)
    else:
        verify(args.kontrol)
    print("Kodlayıcı dosyaları doğrulandı.", args.indir or args.kontrol)
