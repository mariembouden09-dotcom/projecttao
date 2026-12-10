def clean_texts(texts, labels):
    donnees = [
        (texte, label)
        for texte, label in zip(texts, labels)
        if texte.strip()
    ]

    texts_clean = [texte for texte, label in donnees]
    labels_clean = [label for texte, label in donnees]

    return texts_clean, labels_clean

def remove_duplicates(texts, labels):
    seen = set()
    texts_final = []
    labels_final = []

    for texte, label in zip(texts, labels):
        if texte not in seen:
            seen.add(texte)
            texts_final.append(texte)
            labels_final.append(label)

    return texts_final, labels_final