
import torch
import torch.nn as nn

from model import (
    build_cnn_backbone,
    ImageCaptioningModel
)

from text_utils import tokenize


# ======================================
# 1. CHARGER LES EMBEDDINGS
# ======================================

data = torch.load(
    "checkpoints/text_data.pt",
    map_location="cpu",
    weights_only=True
)

embedding = nn.Embedding.from_pretrained(
    data["weights"],
    freeze=data["freeze"],
    padding_idx=0
)

vocab_size = len(data["idx2word"])

print("Vocabulaire :", vocab_size)
print("Embedding :", embedding.weight.shape)


# ======================================
# 2. CONSTRUIRE LE MODELE
# ======================================

cnn = build_cnn_backbone()

model = ImageCaptioningModel(
    cnn_model=cnn,
    embedding_model=embedding,
    lstm_hidden_dim=256
)

model.train()

assert not model.cnn.training
assert all(
    not p.requires_grad for p in model.cnn.parameters()
)

print("ResNet gelé et en mode eval : OK")


# ======================================
# 3. PREPARER UN PETIT BATCH
# ======================================

images = torch.randn(2, 3, 224, 224)

sentences = [
    "A man is walking",
    "A dog is running"
]

caps = torch.tensor([
    tokenize(s, data["word2idx"], max_length=10)
    for s in sentences
], dtype=torch.long)

print("Images :", images.shape)
print("Captions :", caps.shape)


# ======================================
# 4. FORWARD
# ======================================

# Fournir tous les tokens sauf le dernier
outputs = model(images, caps[:, :-1])

print("Outputs :", outputs.shape)

assert outputs.shape == (
    2, 9, vocab_size
)

assert torch.isfinite(outputs).all()


# ======================================
# 5. CALCUL DE LA LOSS
# ======================================

criterion = nn.CrossEntropyLoss(
    ignore_index=0
)

# Prédire le token suivant
targets = caps[:, 1:]

loss = criterion(
    outputs.reshape(-1, vocab_size),
    targets.reshape(-1)
)

print("Loss :", loss.item())

assert torch.isfinite(loss)


# ======================================
# 6. BACKPROPAGATION
# ======================================

loss.backward()

assert model.fc_out.weight.grad is not None
assert model.lstm.lin_i.weight.grad is not None

assert (
    model.attention.attention_layer.weight.grad
    is not None
)

assert all(
    p.grad is None for p in model.cnn.parameters()
)

print("Gradient de la projection : OK")
print("Gradient du LSTM : OK")
print("Gradient de l'attention : OK")
print("ResNet sans gradient : OK")

print("\nEXERCICE 4.a : VALIDÉ")
