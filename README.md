# Türkçe masal cümlelerinde vurgu tespiti

**BERTurk ve Bilge-embedding-1B ile sözcük düzeyinde dizi etiketleme**

[Türkçe makale (PDF)](docs/makale.pdf) · [English paper (PDF)](docs/makale-en.pdf) · [Sunum (PDF)](docs/sunum.pdf) · [Deney tasarımı](DENEY.md) · [Türkçe vurgu kuralları](src/kurallar/README.md) · [Sonuç tabloları](sonuclar/ana-ortalama.csv)

“Kuş **eski taş köprüye** kondu.” cümlesinde model yalnızca “köprüye” sözcüğünü işaretlerse yer bilgisini bulur, ancak vurgunun başlangıcını kaçırır. Bu projede bir tahminin doğru sayılması için vurgulanan sözcük grubunun iki sınırının da referansla eşleşmesi gerekir.

Modeller yalnızca hedef cümleyi görür. İki sabit kodlayıcının üzerinde 8.015 Türkçe masal cümlesiyle dokuz farklı etiketleme başlığı eğitildi. Karşılaştırmanın ana modeli çift yönlü kapılı tekrarlayan birim (BiGRU) ve koşullu rastgele alan (CRF) kullanan H3 başlığıdır.

![Masal, okur ve alan dışı testlerde iki kodlayıcının ortalama tam eşleşme mikro F1 puanları](docs/sonuclar.png)

**En belirgin kazanım katman seçiminde görüldü.** Okur testinde CRF sabitken doğrusal başlığa BiGRU eklemek BERTurk'a 9,22, Bilge'ye 8,20 F1 puanı kazandırdı. Ortak H3 başlığında kodlayıcılar arasındaki 3,68 puanlık farkın %95 güven aralığı −0,47 ile +8,08 puan arasındaydı.

## Hızlı başlangıç

Depoyu indirdikten sonra Python 3.11–3.13 ile proje klasöründe çalıştırın.

```sh
python3 src/dogrula.py
python3 -m src.kurallar
```

İlk komut kayıtlı BIO tahminlerinden 324 puanı ve 108 ortalamayı yeniden hesaplar. İkinci komut yedi Türkçe cümlede etiket önerilerini gerekçeleriyle gösterir. İkisi de yalnızca Python standart kütüphanesini kullanır. Windows'ta `python3` yerine `py -3` kullanılabilir.

**Kapsam.** Depoda 6 eğitilmiş H3 başlığı, örnek sözcük vektörleri, mini eğitim, sonuçların doğrulanması, grafikler ve Qt arayüzü bulunur. Tam eğitim vektörleri, ham derlem ve büyük kodlayıcılar depoya dahil değildir. Yeni bir cümle için seçilen kodlayıcı bir kez indirilir.

Oğuz Çelikel · Kocaeli Üniversitesi · [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license)

## Adım adım çalıştırma

| Amaç | İzlenecek adımlar |
|---|---|
| Makaledeki puanları denetlemek | 1 ve 2. Yalnızca Python gerekir. |
| Hazır örnekte iki modeli karşılaştırmak ve grafikleri çizmek | 1–4 |
| Tam vektörler elinizdeyse 8.015 cümleyle eğitimi tekrarlamak | 1, 3 ve 5 |
| Qt arayüzünü açmak veya yeni bir cümle yazmak | 1, 3 ve 6 |

## 1. Projeyi edinin

GitHub üzerinden **Code → Download ZIP** seçeneğini kullanıp arşivi açın veya aşağıdaki komutlarla depoyu klonlayın.

```sh
git clone https://github.com/Oguz-Celikel/pragmatik-vurgu.git
cd pragmatik-vurgu
```

Terminalde `README.md`, `src` ve `deney` öğelerini birlikte gördüğünüz dizinde çalışın.

Python 3.11–3.13 önerilir. Bu paket Python 3.13 ile sınandı. Python kurulu değilse [Python indirme sayfasından](https://www.python.org/downloads/) edinebilirsiniz.

## 2. Sonuçları kurulum yapmadan kontrol edin

İşletim sisteminize ait komutları sırayla çalıştırın. Bu adımda Python standart kütüphanesi yeterlidir. İnternet bağlantısı, ekran kartı ve model indirme gerekmez.

**Windows · PowerShell**

```powershell
py -3 --version
py -3 src/dogrula.py
```

**macOS veya Linux · Terminal**

```sh
python3 --version
python3 src/dogrula.py
```

Program, kayıtlı tahminleri referans etiketlerle karşılaştırır. Bir vurgunun doğru sayılması için ilk ve son sözcüğü tam eşleşmelidir. Son satırda **“324 koşu-küme sonucu, 108 ortalama ve 6 sınır sayımı doğrulandı.”** yazmalıdır.

### Beklenen sonuçlar

BiGRU + CRF başlığının (H3) tam eşleşme mikro F1 puanları aşağıdadır. Her hücre 42, 43 ve 44 tohumlarıyla yapılan üç eğitimin ortalamasıdır.

| Değerlendirme | Cümle | BERTurk | Bilge-embedding-1B |
|---|---:|---:|---:|
| Masal testi | 354 | %77,99 | %74,37 |
| Okur testi | 120 | %64,21 | %60,53 |
| Alan dışı test | 200 | %47,40 | %43,68 |

Masal testinde onaylı etiketlerle son kural önerileri örtüşür. Okur testinde tek bir okur 24 masaldan 120 cümleyi öneri görmeden etiketlemiştir. Son eğitimde bu referans tekrar kullanılmıştır. Okur testindeki 3,68 puanlık farkın %95 güven aralığı −0,47 ile +8,08 puan arasındadır. Bu örneklemde kesin bir üstünlük gösterilememiştir.

**Yalnızca makaledeki ana puanları denetlemek istiyorsanız burada durabilirsiniz.** Yedi dil bilgisi örneğini görmek için Windows'ta `py -3 -m src.kurallar`, macOS ve Linux'ta `python3 -m src.kurallar` komutunu kullanabilirsiniz.

## 3. Eğitim ve grafikler için ortamı hazırlayın

İlk kurulumda paketlerin indirilmesi için internet bağlantısı gerekir. Aşağıdaki iki bloktan yalnızca işletim sisteminize uygun olanı çalıştırın. Her satırın tamamlanmasını bekleyin.

**Windows · PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PowerShell etkinleştirme betiğine izin vermezse sistem ayarlarını değiştirmeden `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` komutunu kullanın. Sonraki komutların başındaki `python` yerine `.\.venv\Scripts\python.exe` yazın.

**macOS veya Linux · Terminal**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Aynı terminalde devam edin. Terminali kapatıp yeniden açarsanız klasöre dönüp kendi bloğunuzun ikinci satırıyla ortamı tekrar etkinleştirin.

## 4. Tahmini, grafikleri ve testleri çalıştırın

**Örnek tahmin.** Aşağıdaki komut saklanan sözcük vektörleri üzerinde altı eğitilmiş H3 başlığını çalıştırır.

```sh
python src/tahmin.py
```

“Küçük sincap bahçedeki mor şemsiyeyi sakladı.” cümlesinde 42 numaralı tekrarda BERTurk **bahçedeki mor şemsiyeyi** (3/3), Bilge **mor şemsiyeyi** (2/3) seçer. Uyum, seçilen tekrarla tüm sözcüklerde aynı kararı veren tekrar sayısını gösterir. Doğruluk için referans etiketleri gerekir.

**Grafikler ve sayısal denetimler.** Bu komutlar birbirinden bağımsızdır.

```sh
python src/grafikler.py
python src/dogrula.py --bootstrap
python -m unittest discover -s tests -v
```

- Birinci komut `ciktilar/grafikler/` altında dört PNG üretir. Test karşılaştırması, öğrenme eğrileri, katman katkıları ve t-SNE görünümü kayıtlı ölçümlerden çizilir.
- İkinci komut 10.000 eşleştirilmiş yeniden örneklemeyle 54 güven aralığını sınar.
- Son komut 16 birim testi çalıştırır. Başarılıysa son satırda `OK` görünür.

## 5. Eğitimi tekrarlayın

**Önce kısa bir deneme yapın.**

```sh
python src/egit.py
```

Bu komut 24 eğitim ve 6 doğrulama örneğiyle iki dönem çalışır. Eğitim akışını denemek için gereken tüm sayısal örnekler `deney/mini.pt` içinde bulunur.

### Tam eğitim için gereken dosyalar

Tam eğitim, projeye ait iki sözcük vektörü matrisini gerektirir. Bu dosyalar yalnızca tam deney paketinde bulunur. Dosyaları elinizde bulunduruyorsanız `vektorler/berturk.pt` ve `vektorler/bilge.pt` olarak yerleştirin. `deney/vektorler.json` kayıtlı özetleri içerir. Kayıtlı vektörlerden başlayan bu işlemde sabit kodlayıcıların indirilmesine gerek yoktur.

```sh
python src/egit.py --vektorler vektorler --model berturk --baslik H3 --tohum 42
python src/egit.py --vektorler vektorler --model bilge --baslik H3 --tohum 42
```

Her komut, eğitim sonunda seçilen dönemi ve test puanlarını gösterir. 42 numaralı tek tekrarda okur testi için referans değerler BERTurk'ta %59,73 ve Bilge'de %64,24'tür. Adım 2'deki ortalamaları yeniden elde etmek için aynı iki komutu `--tohum 43` ve ardından `--tohum 44` ile de çalıştırın. Her modelin üç okur puanının ortalamasını alın. Donanım ve yazılım sürümleri küçük sayısal farklar yaratabilir.

Her eğitim `ciktilar/` altında yeni bir dizin açar. `history.csv` dönemlere göre kayıpları, `best_head.pt` seçilen ağırlıkları, `predictions.json` tahminleri, `result.json` ise ayrıntılı puanları içerir. `sonuclar/` içindeki özgün ölçümler korunur. Adım 2 ve grafik komutu bu özgün ölçümleri kullanır.

**İsteğe bağlı tam deney.** Aşağıdaki tek komut 54 ana eğitim, 36 kontrol, 30 ek deney ve 30 çapraz doğrulama eğitimi başlatır. Toplam 150 koşu sırayla çalışır. Bu işlem tek bir eğitimden çok daha uzun sürer.

```sh
python src/egit.py --vektorler vektorler --tum
```

## 6. İsteğe bağlı Qt gösterimi

**Hazır örnek için** grafik arayüzü olan bir bilgisayarda şu iki komutu çalıştırın.

```sh
python -m pip install -r requirements-demo.txt
python src/demo.py
```

**Sincap örneği** ve **İki kodlayıcı** seçiliyken **Vurguyu bul** düğmesine basın. Bu örnek için model indirmek gerekmez. Eğitim tohumunu değiştirerek farklı tekrarları inceleyebilirsiniz.

**Ayrıntılı ekran** düğmesi üç inceleme penceresi açar. Bunlar depodaki anonim kayıtlarla çevrimdışı çalışır. Ham cümleler paylaşılmadığından sözcüklerin yerini 1’den başlayan sıra numaraları gösterir. Kayıtlar salt okunurdur.

| Pencere | Nasıl kullanılır? |
|---|---|
| **Veriyi incele** | 9.013 kaydı küme, kaynak, vurgu sayısı veya kimliğe göre süzün. Eğitimde yalnızca referans etiketleri görünür. Diğer 998 cümlede H0–H8 başlıklarını ve 42, 43, 44 tohumlarını seçerek iki modelin kayıtlı tahminlerini karşılaştırın. |
| **Sözcük haritası** | 459 konumdan birine tıklayın. İki haritada aynı sözcük konumu işaretlenir. Kodlayıcı çıkışı ve H5’in SCL izdüşümü arasında geçiş yapabilirsiniz. |
| **Kör test** | Okurun öneri görmeden işaretlediği 120 cümlenin etiketlerini ve son eğitimdeki tahminleri inceleyin. F1 puanları, filtre ne olursa olsun 120 cümlenin tamamına aittir. İlk satır seçili tohumu, ikinci satır üç tekrarın ortalamasını gösterir. |

Alt pencereyi **Kapat**, **Esc** veya **Ctrl+W** (macOS’ta **⌘W**) ile kapatabilirsiniz. **Canlı demo** düğmesi son cümleyi ve tahminleri koruyarak ayrıntı menüsünü gizler. **F11** tam ekranı açıp kapatır. Ana ekranda **Esc** tam ekrandan çıkar.

**Yeni bir cümle için** pencereyi kapatın. Yeni metnin sözcük vektörlerini hesaplamak üzere kullanacağınız kodlayıcıyı bir kez indirin. BERTurk ile başlamak için şu komutları çalıştırın.

```sh
python src/kodlayici.py --indir berturk
python src/demo.py
```

Arayüzde **Yeni cümle** ve **BERTurk** seçin. “Kuş eski taş köprüye kondu.” yazın ve **Vurguyu bul** düğmesine basın. Aynı deneme terminalden `python src/tahmin.py --model berturk "Kuş eski taş köprüye kondu."` komutuyla da yapılabilir.

**Bilge ile yeni metin** için [model erişiminizi](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) kontrol edin. Gerekirse kendi hesabınızla `hf auth login` çalıştırın. Ardından `python src/kodlayici.py --indir bilge` komutunu kullanın. İki model de indirildiğinde yeni cümleler için **İki kodlayıcı** seçilebilir. Canlı gösterim özgün yazımı korur. Eğitimdeki ağız normalleştirmesi serbest girişe uygulanmaz.

## Sık karşılaşılan durumlar

| Belirti | Çözüm |
|---|---|
| `src/dogrula.py` bulunamıyor | Terminalde `dir` veya `ls` çalıştırın. `README.md` ve `src` birlikte görünmelidir. |
| `ModuleNotFoundError` | Adım 3'teki ortamı etkinleştirin. Qt için ayrıca Adım 6'daki kurulum komutunu kullanın. |
| Vektör dosyası bulunamıyor veya özeti uyuşmuyor | Tam vektörler ayrı tutulur. Küçük eğitim için `python src/egit.py` çalıştırın. Tam eğitim için 5. adımdaki dosyalar gerekir. |
| Yeni cümlede model dosyası eksik | Adım 6'daki indirmeyi tamamlayın veya hazır sincap örneğini seçin. |

Model katmanları, veri ayrımları, eğitim parametreleri, deney koşulları ve kaynaklar [DENEY.md](DENEY.md) dosyasında açıklanmıştır. [Kural örneklerinin kapsamı](src/kurallar/README.md) ayrıca belgelenmiştir.
