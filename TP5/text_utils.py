
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from dataset import dataset, train_dataset

WORD2VEC_PATH = Path(
    "/mnt/ssd/word2vec/GoogleNews-vectors-negative300.bin"
)

SAVE_PATH = Path("checkpoints/text_data.pt")

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]


def tokenize(sentence, word2idx, max_length=20):
    words = sentence.lower().split()

    # Réserver de la place pour BOS et EOS
    words = words[:max_length - 2]

    ids = [BOS]
    ids += [word2idx.get(w, UNK) for w in words]
    ids += [EOS]

    ids += [PAD] * (max_length - len(ids))
    return ids


def untokenize(tokens, idx2word):
    words = []

    for token in tokens:
        idx = int(token)

        if idx == EOS:
            break

        if idx in (PAD, BOS):
            continue

        words.append(idx2word[idx])

    return " ".join(words)


def build_vocabulary():
    counter = Counter()

    # Construire le vocabulaire uniquement sur Train
    for idx in train_dataset.indices:
        image_id = dataset.ids[idx]

        for caption in dataset.annotations[image_id]:
            counter.update(caption.lower().split())

    idx2word = SPECIAL + sorted(counter.keys())
    word2idx = {
        word: idx for idx, word in enumerate(idx2word)
    }

    return word2idx, idx2word


def create_embedding_layer(word2idx, randomized=False):
    dim = 300
    rng = np.random.default_rng(42)

    # Initialisation des mots non présents dans Word2Vec
    weights = rng.normal(
        0, 0.05, (len(word2idx), dim)
    ).astype(np.float32)

    weights[PAD] = 0.0
    found = set()

    if not randomized:
        if not WORD2VEC_PATH.is_file():
            raise FileNotFoundError(WORD2VEC_PATH)

        with open(WORD2VEC_PATH, "rb") as f:
            n_words, vec_dim = map(
                int, f.readline().split()
            )

            assert vec_dim == dim

            # Lecture progressive : ne charge pas
            # tous les vecteurs GoogleNews en RAM
            for _ in range(n_words):
                raw_word = bytearray()

                while True:
                    char = f.read(1)
                    if not char:
                        raise EOFError(
                            "Fichier Word2Vec incomplet"
                        )
                    if char == b" ":
                        break
                    if char not in (b"\n", b"\r"):
                        raw_word.extend(char)

                raw_vector = f.read(4 * dim)

                if len(raw_vector) != 4 * dim:
                    raise EOFError(
                        "Vecteur Word2Vec incomplet"
                    )

                word = raw_word.decode(
                    "utf-8", errors="replace"
                ).lower()

                if word in word2idx and word not in found:
                    weights[word2idx[word]] = np.frombuffer(
                        raw_vector, dtype="<f4"
                    )
                    found.add(word)

    tensor_weights = torch.from_numpy(weights)

    embedding = nn.Embedding.from_pretrained(
        tensor_weights,
        freeze=not randomized,
        padding_idx=PAD
    )

    return embedding, len(found)


if __name__ == "__main__":
    SAVE_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    word2idx, idx2word = build_vocabulary()

    print("Taille du vocabulaire :", len(word2idx))

    embedding, matched = create_embedding_layer(
        word2idx, randomized=False
    )

    torch.save({
        "weights": embedding.weight.detach().cpu(),
        "word2idx": word2idx,
        "idx2word": idx2word,
        "matched": matched,
        "freeze": True
    }, SAVE_PATH)

    print("Mots trouvés dans Word2Vec :", matched)
    print("Dimensions embeddings :",
          tuple(embedding.weight.shape))

    example = "A man is walking"
    tokens = tokenize(example, word2idx)

    print("Exemple :", example)
    print("Tokens :", tokens)
    print("Décodage :", untokenize(tokens, idx2word))
    print("Fichier sauvegardé :", SAVE_PATH)
