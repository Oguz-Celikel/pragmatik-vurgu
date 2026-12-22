# Vurgu etiketleri nasıl önerildi?

Paketin ana klasöründe aşağıdaki komutu çalıştırın. Bu örnekler yalnızca Python standart kütüphanesini kullanır.

    python3 -B -m src.kurallar

Yedi kısa cümle için program, sözcüklerin dil bilgisel çözümünden bir vurgu önerisi ve gerekçe üretir. Örneğin “Çocuk çok sevinçliymiş.” cümlesinde “çok sevinçliymiş” birlikte seçilir. “Çocuk bu habere çok sevindi.” cümlesinde yalnızca “çok” seçilir. Her iki durumda da öneriyi bir okur değerlendirmelidir.

## Kodun izlediği sıra

1. `__main__.py` içindeki örneklerde sözcük türü ve ek bilgisi elle hazırlanmıştır. Hazır vurgu etiketi okunmaz. Kendi çözümleyicinizi bağlamak için `src.kurallar.oner(words, analyze)` işlevini kullanın. Çözümleyici, her sözcük için sırayla bir dize döndürür. Örneğin `Verb|1|Verb|None|Verb,Prog1,A3sg` dizisi sırasıyla sözcük türünü, parça sayısını, kök türünü, ikincil türü ve biçimbirimleri kodlar.
2. `agiz.py`, tanınmayan çekimlere standart okuma önerir. “Yatıyo.” biçiminin “yatıyor.” olarak kabulü için yeni çözümde şimdiki zaman eki doğrulanır. Sözcüklerin sırası ve sayısı korunur.
3. `kural.py` ve `obek.py` yüklem, soru ve bağlaçları inceleyerek ilk adayı belirler. `tamlama.py`, `sozgrubu.py` ve `devrik.py` söz gruplarını ve devrik cümleleri ele alır. `derece.py`, `ek.py`, `deyim.py`, `unvan.py` ve `edat.py` öneriyi sırayla gözden geçirir.
4. `aralik.py`, sıfırdan başlayan ve bitişi hariç tutan sözcük aralıklarını BIO etiketlerine dönüştürür. O (0) vurgu dışı sözcüğü, B (1) başlangıcı, I (2) devamı gösterir.

## Kapsam

Bu bölüm, çalışmadaki `dogal_vurgu_*.py` modüllerinden ayrılmış bir öğretim örneğidir. Özgün işlemde kullanılan Zemberek yerine örneklerin biçimbilim bilgisi sağlanmıştır. Java, ağ bağlantısı, harici deyim sözlüğü, toplu güncelleme kodu ve Qt arayüzü gerekmez. Ağız normalleştirmesi bazı şimdiki ve gelecek zaman biçimleriyle sınırlıdır. BIO yardımcıları sadeleştirilmiştir.

Bu kurallar etiket hazırlığına aittir. Örnek çıktılar sinir ağlarının tahminlerini veya insan onaylarını temsil etmez. Tüm derlemin son etiketlerini yalnızca bu kodla yeniden üretmek mümkün değildir.
