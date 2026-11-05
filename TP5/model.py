
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models


# ======================================
# EXERCICE 2 : RESNET50
# ======================================

def build_cnn_backbone():
    resnet_pretrained = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    # Retirer les deux dernières couches
    cnn_features = nn.Sequential(
        *list(resnet_pretrained.children())[:-2]
    )

    # Freeze
    for param in cnn_features.parameters():
        param.requires_grad = False

    cnn_features.eval()

    return cnn_features


# ======================================
# EXERCICE 3.a : ATTENTION SPATIALE
# ======================================

class AttentionModule(nn.Module):

    def __init__(self, feature_dim, hidden_dim):
        super().__init__()

        # Calcul d'un score par région spatiale
        self.attention_layer = nn.Conv2d(
            feature_dim + hidden_dim,
            1,
            kernel_size=1
        )

    def forward(self, features, hidden_state):

        # features : (batch, 2048, 7, 7)
        # hidden_state : (batch, hidden_dim)

        batch_size, channels, h, w = features.shape

        # 1. Étaler l'état caché sur les 49 régions
        hidden_state_expanded = (
            hidden_state
            .unsqueeze(2)
            .unsqueeze(3)
            .repeat(1, 1, h, w)
        )

        # 2. Concaténer sur la dimension des canaux
        concat_features = torch.cat(
            (features, hidden_state_expanded),
            dim=1
        )

        # 3. Calculer les scores spatiaux
        attention_scores = self.attention_layer(
            concat_features
        ).squeeze(1)

        # 4. Softmax sur les 49 régions
        attention_weights = F.softmax(
            attention_scores.view(batch_size, -1),
            dim=1
        )

        attention_weights = attention_weights.view(
            batch_size, h, w
        )

        # 5. Somme pondérée des caractéristiques
        context_vector = torch.sum(
            features * attention_weights.unsqueeze(1),
            dim=(2, 3)
        )

        return context_vector, attention_weights



# ======================================
# EXERCICE 3.b : LSTM AVEC ATTENTION
# ======================================

class LSTMWithAttention(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        attention_module,
        attention_size
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.attention_module = attention_module

        # Contexte visuel + mot + état caché
        total_dim = input_size + hidden_size + attention_size

        # Les 4 transformations du LSTM
        self.lin_i = nn.Linear(total_dim, hidden_size)
        self.lin_f = nn.Linear(total_dim, hidden_size)
        self.lin_c = nn.Linear(total_dim, hidden_size)
        self.lin_o = nn.Linear(total_dim, hidden_size)

        self.init_weights()

    def init_weights(self):
        # Initialisation demandée dans l'énoncé
        stdv = 1.0 / (self.hidden_size ** 0.5)

        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, x, features, init_states=None):

        # x : (batch_size, seq_len, input_size)
        # features : (batch_size, 2048, 7, 7)

        bs, seq_sz, _ = x.size()

        hidden_seq = []

        # Initialisation des états
        if init_states is None:
            h_t = x.new_zeros(bs, self.hidden_size)
            c_t = x.new_zeros(bs, self.hidden_size)
        else:
            h_t, c_t = init_states

        # Traitement mot par mot
        for t in range(seq_sz):

            x_t = x[:, t, :]

            # 1. Attention visuelle
            att_t, _ = self.attention_module(
                features, h_t
            )

            # 2. Combiner contexte, mot et mémoire
            concat = torch.cat(
                (att_t, x_t, h_t),
                dim=1
            )

            # 3. Calculer les portes
            i_t = torch.sigmoid(self.lin_i(concat))
            f_t = torch.sigmoid(self.lin_f(concat))
            g_t = torch.tanh(self.lin_c(concat))
            o_t = torch.sigmoid(self.lin_o(concat))

            # 4. Nouvelle mémoire
            c_t = f_t * c_t + i_t * g_t

            # 5. Nouvel état caché
            h_t = o_t * torch.tanh(c_t)

            # 6. Sauvegarder la sortie du pas courant
            hidden_seq.append(h_t.unsqueeze(1))

        # Concaténer les sorties temporelles
        hidden_seq = torch.cat(
            hidden_seq, dim=1
        )

        return hidden_seq, (h_t, c_t)



# ======================================
# EXERCICE 4.a : MODELE GLOBAL
# ======================================

class ImageCaptioningModel(nn.Module):

    def __init__(
        self,
        cnn_model,
        embedding_model,
        lstm_hidden_dim
    ):
        super().__init__()

        # ResNet50 déjà tronqué et gelé
        self.cnn = cnn_model

        self.attention = AttentionModule(
            feature_dim=2048,
            hidden_dim=lstm_hidden_dim
        )

        self.embeddings = embedding_model

        vocab_size = embedding_model.weight.shape[0]
        emb_dim = embedding_model.weight.shape[1]

        self.lstm = LSTMWithAttention(
            input_size=emb_dim,
            hidden_size=lstm_hidden_dim,
            attention_module=self.attention,
            attention_size=2048
        )

        # Projection vers le vocabulaire
        self.fc_out = nn.Linear(
            lstm_hidden_dim,
            vocab_size
        )

    def train(self, mode=True):
        super().train(mode)

        # Conserver BatchNorm de ResNet en évaluation
        self.cnn.eval()

        return self

    def forward(self, images, captions):

        # ResNet50 gelé :
        # pas de calcul de gradients pour le CNN
        with torch.no_grad():
            cnn_features = self.cnn(images)

        # Transformer les indices en embeddings
        emb = self.embeddings(captions)

        # LSTM personnalisé avec attention
        lstm_outputs, (hidden_state, cell_state) = (
            self.lstm(emb, cnn_features)
        )

        # Prédiction des mots du vocabulaire
        output = self.fc_out(lstm_outputs)

        return output



# ======================================
# TESTS EXERCICES 2 ET 3.a
# ======================================

if __name__ == "__main__":

    print("\n=== TEST RESNET50 ===")

    cnn = build_cnn_backbone()

    images = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        features = cnn(images)

    print("Images :", images.shape)
    print("Features :", features.shape)
    print(
        "Poids gelés :",
        all(not p.requires_grad for p in cnn.parameters())
    )

    assert features.shape == (2, 2048, 7, 7)

    print("Exercice 2 : VALIDÉ")

    print("\n=== TEST ATTENTION ===")

    hidden_dim = 256

    attention = AttentionModule(
        feature_dim=2048,
        hidden_dim=hidden_dim
    )

    hidden_state = torch.randn(2, hidden_dim)

    context, weights = attention(
        features, hidden_state
    )

    print("Features :", features.shape)
    print("Hidden state :", hidden_state.shape)
    print("Context vector :", context.shape)
    print("Attention weights :", weights.shape)

    print(
        "Somme des poids :",
        weights.sum(dim=(1, 2))
    )

    assert context.shape == (2, 2048)
    assert weights.shape == (2, 7, 7)

    # La somme des 49 poids doit valoir 1
    assert torch.allclose(
        weights.sum(dim=(1, 2)),
        torch.ones(2),
        atol=1e-6
    )

    # Vérifier que les valeurs sont finies
    assert torch.isfinite(context).all()
    assert torch.isfinite(weights).all()

    # Vérifier la rétropropagation dans l'attention
    context.mean().backward()
    assert attention.attention_layer.weight.grad is not None

    print("Rétropropagation : OK")
    print("Exercice 3.a : VALIDÉ")
