"""Temsili biçimbilim girdilerinden, talep anında vurgu önerisi üret."""
from . import oner
from .aralik import to_spans

# Bu kısa çözümlemeler yalnız örneklere aittir. Vurgu bilgisi içermez.
AD = "Noun|1|Noun|None|Noun,A3sg"
OZEL = "Noun|1|Noun|ProperNoun|Noun,A3sg"
GECMIS = "Verb|1|Verb|None|Verb,Past,A3sg"
ZARF = "Adverb|1|Adverb|None|Adv"
COZUM = {
    "Çocuk": AD,
    "kitabı": AD + ",Acc",
    "masaya": AD + ",Dat",
    "bıraktı.": GECMIS,
    "bıraktı?": GECMIS,
    "nereye": "Pronoun|1|Pronoun|QuestionPron|Pron,A3sg,Dat",
    "çok": ZARF,
    "sevinçliymiş.": "Verb|1|Adjective|None|Adj,Zero,Verb,Narr,A3sg",
    "bu": "Determiner|1|Determiner|None|Det",
    "habere": AD + ",Dat",
    "sevindi.": GECMIS,
    "Ayşe": OZEL,
    "Hanım": AD,
    "mı": "Question|1|Question|None|Ques",
    "geldi?": GECMIS,
    "Köpek": AD,
    "bahçede": AD + ",Loc",
    "yatıyo.": "Unknown|1|-|-|-",
    "yatıyor.": "Verb|1|Verb|None|Verb,Prog1,A3sg",
    "Meyveyi": AD + ",Acc",
    "ısırdığı": "Noun|1|Verb|None|Verb,PastPart,Noun,A3sg,P3sg",
    "gibi": "PostPositive|1|PostPositive|None|Postp",
    "tükürmüş.": "Verb|1|Verb|None|Verb,Narr,A3sg",
}
ORNEKLER = (
    "Çocuk kitabı masaya bıraktı.",
    "Çocuk kitabı nereye bıraktı?",
    "Çocuk çok sevinçliymiş.",
    "Çocuk bu habere çok sevindi.",
    "Ayşe Hanım mı geldi?",
    "Köpek bahçede yatıyo.",
    "Meyveyi ısırdığı gibi tükürmüş.",
)


def cozumle(words):
    return [COZUM[word] for word in words]


def main():
    for sentence in ORNEKLER:
        words, row = oner(sentence.split(), cozumle)
        labels = row["label_ids"]
        spans = [" ".join(words[a:b]) for a, b in to_spans(labels)]
        print(sentence)
        if words != sentence.split():
            print("  Standart okuma →", " ".join(words))
        print("  BIO →", " ".join("OBI"[i] for i in labels) or "Kararsız")
        print("  Öneri →", " / ".join(spans) or "—")
        print(" ", row["reason"], "\n")


if __name__ == "__main__":
    main()
