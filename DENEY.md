# Deney rehberi

## Araştırma sorusu

Bir Türkçe masal cümlesi verildiğinde, vurgulanan sözcüklerin başlangıç ve bitişi yalnızca bu cümleden tahmin edilebilir mi? Altın standart olarak insanın onayladığı yazılı etiketler kullanılır. Ses kaydı, komşu cümle ve bağlam sorusu modele girmez.

“Kuş **eski taş köprüye** kondu.” örneğinde etiketler sırasıyla O, B, I, I, O'dur. B vurguyu başlatır, I sürdürür, O vurgunun dışındadır. Bir cümlede birden çok B bulunabilir. Yalnız “köprüye” seçilirse bir yanlış pozitif ve bir yanlış negatif sayılır. Tam eşleşme mikro F1, küme genelinde 2TP / (2TP + FP + FN) ile hesaplanır. Her tekrar önce ayrı puanlanır.

## Kodda izlenecek sıra

| Kaynak | Görev |
|---|---|
| `src/kurallar/` | Etiket hazırlığında kullanılan dilsel kararların yedi örnekle gösterimi |
| `src/kodlayici.py` | Kodlayıcı dosyalarının denetimi, alt parça hizalama ve sözcük vektörleri |
| `src/veri.py` | Sözcük vektörleri ile hedeflerin ayrılması, masal grupları ve çapraz doğrulama |
| `src/dogal_egitim_baslik.py` | Özgün dokuz başlık, BIO kısıtları, CRF, Viterbi ve SCL |
| `src/egit.py`, `src/islemler.py`, `src/hedef.py` | Eğitim, kayıp terimleri, model seçimi, ölçüm ve yardımcı deneyler |
| `src/bio.py`, `src/dogrula.py` | BIO aralıklarına dönüşüm ve saklanan tahminlerden sonuçların bağımsız denetimi |
| `src/kayit.py`, `src/tahmin.py`, `src/demo.py` | H3 ağırlıklarını yükleme, komut satırından çıkarım ve Qt gösterimi |
| `src/inceleme.py`, `src/paneller.py`, `src/harita.py` | Anonim BIO kayıtları ile 54 koşunun tahminlerini eşleştirme, okur testi F1 puanlarını hesaplama ve etkileşimli t-SNE haritası |
| `src/grafikler.py` | Ölçüm tablolarından dört PNG şekli üretme |
| `tests/` | Başlıklar, veri ayrımları, BIO, kayıp, tahmin ve tekrar planı için birim testleri |

## Verinin kapsamı

| Küme | Cümle | Grup | Tekil onay | Toplu onay |
|---|---:|---:|---:|---:|
| Eğitim | 8.015 | 1.118 | 2.867 | 5.148 |
| Doğrulama | 324 | 15 | 3 | 321 |
| Masal testi | 354 | 15 | 4 | 350 |
| Okur testi | 120 | 24 | 120 | 0 |
| Alan dışı test | 200 | 200 | 0 | 200 |

Bir grup, masallarda bir anlatıyı, alan dışı veride bir metni temsil eder. Alan dışı testte 100 tweet ve 100 ürün yorumu vardır. Duygu sınıfları eğitim hedefi olarak kullanılmaz. Farklı masal testleri farklı metinler içerdiğinden puan farkı tek başına etiketleme yöntemiyle açıklanamaz.

`deney/veri.json.gz` her kayıt için kimlik, grup, kaynak, bölüm, onay türü ve sözcük başına 0/1/2 hedeflerini içerir. Vektör satırları `start` veya özgün yazım için `raw_start` konumundan başlayarak `length` sözcük boyunca okunur. İndisler sıfırdan başlar ve bitiş hariçtir. Etiketler modele özellik olarak verilmez. Aynı sözcük dizisinin sayısal gösterimi yeniden kullanılabilir. Normalleştirilmiş ve özgün varyantlar bulunduğundan vektör satırı sayısı cümle sayısı ile karıştırılmamalıdır.

`deney/mini.pt` eğitim sırasındaki ilk 24 ve doğrulamadaki ilk 6 cümleyi içerir. Tam eğitimde her kodlayıcı için 76.205 satırlık birer kayan nokta matrisi kullanılır. Bu iki büyük matris, ham metinler, kişisel onay geçmişi ve büyük kodlayıcı ağırlıkları depoda bulunmaz. Bu sürümle yeniden eğitim kayıtlı sözcük vektörlerinden başlar. Ham derlemi indirme, dilsel çözümleme ve insan onayı aşamaları tekrarlanmaz.

## Modeller

Kodlayıcılar sabittir. Son gizli katmandaki özel belirteçler dışarıda tutulur ve aynı sözcüğün alt parçaları ortalanır. N cümle sayısı, W en uzun sözcük dizisinin uzunluğudur. Her iki modelin başlıkları kendi ağırlıklarını öğrenir.

```text
Cümle → alt parçalar → sabit kodlayıcı → sözcük başına ortalama
[N,W,768 veya 2048] → doğrusal izdüşüm → [N,W,256] → dropout
→ seçili başlık → [N,W,3] → BIO dizisi → vurgunun sözcük sınırları
```

| Kimlik | Dizi katmanı | Öğrenilen CRF geçişleri | Yardımcı SCL |
|---|---|---|---|
| H0 | Doğrusal | Yok | Yok |
| H1 | Doğrusal | Var | Yok |
| H2 | Doğrusal | Var | Var |
| **H3** | **BiGRU** | **Var** | **Yok** |
| H4 | BiLSTM | Var | Yok |
| H5 | BiGRU | Var | Var |
| H6 | BiLSTM | Var | Var |
| H7 | BiGRU | Yok | Yok |
| H8 | BiLSTM | Yok | Yok |

BiGRU ve BiLSTM ileri ve geri yönlerde 128'er boyut kullanır. Birleştirilmiş gösterim 256 boyutludur. H3 başlığında BERTurk için 494.098, Bilge için 821.778 parametre eğitilir. Fark girdi boyutundan kaynaklanır. CRF etiketler arası geçişleri öğrenir. Tüm başlıklarda Viterbi çözümlemesi geçersiz BIO başlangıçlarını ve O → I geçişini engeller.

SCL, aynı BIO etiketli sözcükleri yakınlaştıran yardımcı denetimli karşıtlık kaybıdır. Her sınıftan en fazla 64 konum seçilir. Sözcük gösterimleri 128 boyuta yansıtılır ve birim uzunluğa ölçeklenir. Sıcaklık 0,1 ve kayıp katsayısı 0,1'dir. Pozitif eşi olmayan konumlar ortalamaya girmez.

## Eğitim planı

AdamW, öğrenme oranı 0,001, ağırlık azalması 0,01, dropout 0,20, yığın boyutu 32, gradyan norm sınırı 1 ve en çok 20 dönem kullanılır. Üç dönem boyunca iyileşme görülmezse eğitim durur. En yüksek doğrulama F1'inin ilk görüldüğü dönem seçilir. Ana deneyde 42, 43 ve 44 tohumları kullanılır.

| Koşu sayısı | Koşul | Amaç |
|---:|---|---|
| 54 | `main` | İki kodlayıcı × dokuz başlık × üç tohum |
| 36 | `raw`, `title`, `edat`, `raw_title`, `raw_edat`, `individual` | H3 üzerinde özgün yazım, unvan ve edat yardımcı kayıpları, tekil onay karşılaştırması |
| 30 | `n25`, `n50`, `n75`, `plateau`, `focal` | Eğitim grubu oranı, doğrulama kaybına göre öğrenme oranı ve yardımcı Focal Loss. Yalnız doğrulama kümesinde ölçülür. |
| 30 | `fold0` – `fold4` | Tekil onaylı masal gruplarında beş katlı çapraz doğrulama. Sonradan incelenen 100 kayıt yalnız eğitimde kalır. |

Tam vektörler mevcutsa belirli bir koşul için örnek komut `python src/egit.py --vektorler vektorler --model berturk --baslik H3 --tohum 42 --kosul n25` şeklindedir. Her eğitim için `history.csv`, `best_head.pt`, `predictions.json` ve `result.json` üretilir. SCL etkinse sınıf örnek sayıları `scl_pairs.csv` dosyasına kaydedilir.

## Sonuçları okuma

- `ana-kosular.csv` her tohumun puanını 0–1 aralığında, `ana-ortalama.csv` üç tekrarın ortalamasını yüzde olarak verir. `farklar.csv` farkları ve güven aralıklarını yüzde puan olarak verir.
- `tahminler.csv.gz` 998 farklı değerlendirme cümlesinin referans etiketlerini ve 54 ana koşunun tahminlerini taşır. OOD, tweet ve yorum satırlarının birleşimidir. `sinir.csv` tek ve çok sözcüklü vurguların isabetlerini içerir.
- `gecmis.csv` dönem kayıtlarını, `kontrol.csv`, `ek.csv` ve `capraz.csv` diğer deneyleri özetler. Çapraz doğrulamada beş katın ayrı tutulan tahminleri aynı kodlayıcı ve tohum için birleştirilir.
- t-SNE şekli saklanan iki boyutlu koordinatlardan çizilir. Bu görünüm yerel komşulukları incelemek içindir. Model üstünlüğü F1 ve güven aralıklarıyla değerlendirilir.
- Özgün eğitim vektörleri Apple MPS üzerinde BERTurk için float32, Bilge için bfloat16 kullanılarak çıkarılmıştır. Okur vektörleri CPU üzerinde float32 ile hesaplanmıştır. Başlıklar CPU üzerinde eğitilmiştir. İşlemci ve kütüphane sürümü sayısal sonuçları etkileyebilir.

## Kaynaklar ve ortam

- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) ve [Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B). Yerel dosyalar `deney/kodlayicilar.json` içindeki SHA-256 özetleri ile doğrulanır. Bilge'nin çift yönlü özel model tanımı bu denetimden sonra yüklenir. Varsayılan model dizini `assets/` olup `VURGU_MODELLER` ile değiştirilebilir.
- [Türkiye Kültür Portalı](https://www.kulturportali.gov.tr/portal/masallar-1), [MEB Ezop Masalları](https://madenlerilkokulu.meb.k12.tr/meb_iys_dosyalar/48/11/706374/dosyalar/2020_12/16130429_ezop_masallary.pdf) ve [Türkçe Masallar Extended](https://huggingface.co/datasets/ceyyyh/turkce_masallar_extended).
- [Türkçe tweetler](https://huggingface.co/datasets/yankihue/tweets-turkish) ve [ürün yorumları](https://huggingface.co/datasets/maydogan/Turkish_SentimentAnalysis_TRSAv1).
- Denetlenen yerel ortamda Python 3.13.15, PyTorch 2.15.0, NumPy 2.5.4, Matplotlib 3.11.2, PySide6-Essentials 6.12.1, Transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2 ve safetensors 0.8.0 kullanıldı.
- [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license). Modele ilişkin özgün bildirimler `bildirimler/Bilge/` dizinindedir.
