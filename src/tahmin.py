"""H3 çıkarımı. Cümlesiz çalıştırıldığında sincap örneğinin sözcük vektörlerini kullanır."""
import argparse
import contextlib
import json
import sys

SEEDS = (42, 43, 44)
MODELS = {"berturk": "BERTurk", "bilge": "Bilge-embedding-1B"}
SAMPLE = "Küçük sincap bahçedeki mor şemsiyeyi sakladı."


def predict(sentence=None, model="ikisi"):
    """Her kodlayıcının aynı sözcüklerini üç ayrı BiGRU + CRF ağına ver."""
    import torch
    from kodlayici import DIMS
    from kayit import example, load_head

    if model not in (*MODELS, "ikisi"):
        raise ValueError("Geçersiz kodlayıcı.")
    saved = sentence is None
    words = (SAMPLE if saved else sentence).split()
    if not words or not any(char.isalnum() for word in words for char in word):
        raise ValueError("En az bir harf veya rakam içeren bir cümle girin.")
    if len(words) > 160 or len(" ".join(words)) > 2400:
        raise ValueError("En fazla 160 sözcük ve 2.400 karakter kullanın.")
    results = {}
    with torch.inference_mode():
        for name in MODELS if model == "ikisi" else (model,):
            if saved:
                original, x = example(name)
                if original.split() != words:
                    raise ValueError("Örnek cümle ile kayıtlı girdi eşleşmiyor.")
            else:
                from kodlayici import load_encoder, encode_batch
                net, tokenizer = load_encoder(name, "cpu")
                # Özgün yazımı koru. Canlı girdi Java ile normalleştirilmez.
                x, = encode_batch(net, tokenizer, [words], "cpu")
                del net, tokenizer
            if tuple(x.shape) != (len(words), DIMS[name]) or not torch.isfinite(x).all():
                raise ValueError("Sözcük vektörleri geçersiz.")
            mask = torch.ones((1, len(words)), dtype=torch.bool)
            trials = []
            for seed in SEEDS:
                head = load_head(name, seed)
                scores, _ = head(x.unsqueeze(0), mask)
                tags, = head.decode(scores, mask)
                trials.append(tags)
            results[name] = trials
    return dict(words=words, saved=saved, seeds=SEEDS, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentence", nargs="?", help="Yeni cümle (tırnak içinde, özgün yazımla)")
    parser.add_argument("--model", choices=(*MODELS, "ikisi"), default="ikisi")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--json", action="store_true", help="Üç tekrarın tümünü JSON olarak yaz.")
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            out = predict(args.sentence, args.model)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Tahmin yapılamadı. {exc}\n")
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
        return
    from bio import to_spans
    print("Kayıtlı sözcük vektörleri • H3 yeniden çalıştırıldı" if out["saved"]
          else "Canlı çıkarım • Özgün yazım, Java ile normalleştirme yok")
    print(" ".join(out["words"]))
    for name, trials in out["results"].items():
        tags = trials[SEEDS.index(args.seed)]
        spans = [" ".join(out["words"][a:b]) for a, b in to_spans(tags)]
        print(f"{MODELS[name]} • tohum {args.seed} • uyum {trials.count(tags)}/3")
        print(" ".join("OBI"[tag] for tag in tags))
        print(" | ".join(spans) if spans else "Vurgu bulunamadı.")


if __name__ == "__main__":
    main()
