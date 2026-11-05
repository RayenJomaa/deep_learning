
import torch

from model import AttentionModule, LSTMWithAttention


# Paramètres du test
batch_size = 2
seq_len = 5
embedding_dim = 300
hidden_dim = 256
feature_dim = 2048

# Simuler les sorties des embeddings
x = torch.randn(
    batch_size, seq_len, embedding_dim
)

# Simuler les cartes visuelles de ResNet50
features = torch.randn(
    batch_size, feature_dim, 7, 7
)

# Attention
attention = AttentionModule(
    feature_dim=feature_dim,
    hidden_dim=hidden_dim
)

# LSTM personnalisé
lstm = LSTMWithAttention(
    input_size=embedding_dim,
    hidden_size=hidden_dim,
    attention_module=attention,
    attention_size=feature_dim
)

# Forward
hidden_seq, (h_t, c_t) = lstm(x, features)

print("=== TEST LSTM WITH ATTENTION ===")

print("Entrée embeddings :", x.shape)
print("Features CNN :", features.shape)
print("Séquence cachée :", hidden_seq.shape)
print("Dernier hidden state :", h_t.shape)
print("Dernier cell state :", c_t.shape)

# Vérifier les dimensions
assert hidden_seq.shape == (
    batch_size, seq_len, hidden_dim
)

assert h_t.shape == (batch_size, hidden_dim)
assert c_t.shape == (batch_size, hidden_dim)

# Vérifier les valeurs
assert torch.isfinite(hidden_seq).all()

# Vérifier que la rétropropagation fonctionne
loss = hidden_seq.square().mean()
loss.backward()

for name in ("lin_i", "lin_f", "lin_c", "lin_o"):
    layer = getattr(lstm, name)
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()

assert attention.attention_layer.weight.grad is not None

print("Rétropropagation LSTM : OK")
print("Rétropropagation Attention : OK")
print("Exercice 3.b : VALIDÉ")
