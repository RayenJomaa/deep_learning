# TP7

# Exercice 0

## Environnement

| Élément | Valeur |
|---|---|
| Python | 3.10.21 |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| torchvision | 0.29.2+cu132 |
| TensorBoard | 2.20.0 |
| GPU | NVIDIA H100 NVL |
| Mémoire GPU | 100 Go |
| bf16 | supporté |
| CPU du job | 4 |

---

# Exercice 1

## 1.1 Test de la perte NT-Xent

Le test de la perte donne :

| Cas testé | Perte |
|---|---:|
| Deux vues identiques | 1.5690 |
| Deux vues indépendantes | 6.3559 |
| Toutes les représentations égales | 6.2364 |

Pour le dernier cas :

```math
\log(2N-1)=6.23637
```

La valeur obtenue est pratiquement identique. Lorsque toutes les représentations sont égales, le modèle ne peut pas distinguer le positif des autres exemples.

Pour l'entraînement avec un batch de 512, la perte initiale vaut `6.8997`.

```math
\log(2\times512-1)=\log(1023)\approx6.93
```

La valeur de départ est donc proche de celle attendue lorsque les représentations ne sont pas encore structurées.

---

## 1.2 Taille de la matrice des logits

Pour `N = 512`, SimCLR construit deux vues de chaque image, soit :

```text
2N = 1024 représentations
```

La matrice des similarités est donc de taille :

```text
1024 × 1024
```

Pour chaque ancre, on a un positif et `1022` négatifs.

En fp32, la matrice des logits occupe environ :

```math
1024^2\times4\approx4\text{ MiB}
```

Le pic mémoire mesuré pendant l'entraînement est pourtant de `2.64 Go`.

La matrice des logits représente donc une petite partie de la mémoire totale. Le reste est principalement utilisé par les activations du ResNet, les gradients, les paramètres du réseau, l'optimiseur et les images du batch.

---

## 1.3 Résultats SimCLR

Pour l'entraînement de 30 époques :

| Mesure | Résultat |
|---|---:|
| Batch | 512 |
| Température | 0.2 |
| Perte initiale | 6.8997 |
| Perte finale | 3.0804 |
| k-NN final | 0.7804 |
| Alignement | 0.2962 |
| Uniformité | -3.7672 |
| Temps par époque | 15.6 s |
| Temps total | 9.9 min |
| Pic mémoire | 2.64 Go |

La précision k-NN évolue comme suit :

| Époque | k-NN |
|---:|---:|
| 5 | 0.6206 |
| 10 | 0.6786 |
| 15 | 0.7081 |
| 20 | 0.7409 |
| 25 | 0.7687 |
| 30 | 0.7804 |

![Perte SimCLR](figures/ex1_loss.png)

![Précision k-NN pendant SimCLR](figures/ex1_knn.png)

La précision k-NN continue à augmenter jusqu'à la dernière époque, de `62.06 %` à l'époque 5 jusqu'à `78.04 %` à l'époque 30.

La perte continue également à diminuer en fin d'entraînement. Le modèle pourrait donc encore progresser avec un budget plus important.

---

## 1.4 Faux négatifs

CIFAR-10 contient 10 classes relativement équilibrées.

En première approximation, environ 10 % des exemples considérés comme négatifs peuvent appartenir à la même classe que l'ancre.

Ils sont alors traités comme des négatifs par InfoNCE alors qu'ils peuvent avoir le même contenu sémantique.

Cela peut devenir gênant lorsque la représentation commence à bien regrouper les images d'une même classe.

---

## 1.5 Masquage de la diagonale

Les embeddings sont normalisés. La similarité cosinus d'un vecteur avec lui-même vaut donc :

```math
s_{ii}=1
```

Sans masquage de la diagonale, chaque représentation serait comparée à elle-même avec une similarité maximale.

Ce terme ne correspond ni au positif associé à l'autre vue, ni à un vrai négatif. La diagonale est donc mise à `-inf` avant le calcul de la cross-entropy.

---

# Exercice 2

## 2.1 Résultats avec 100 % des étiquettes

| Encodeur | Époque | k-NN | Sonde linéaire |
|---|---:|---:|---:|
| Aléatoire | - | 0.3901 | 0.4264 |
| SimCLR référence | 10 | 0.6687 | 0.7315 |
| SimCLR référence | 25 | 0.7034 | 0.7593 |
| SimCLR 30 époques | 30 | 0.7800 | 0.8110 |
| SimCLR référence | 50 | 0.7264 | 0.7700 |
| SimCLR référence | 100 | 0.7140 | 0.7751 |
| SimCLR référence | 200 | 0.7503 | 0.7957 |
| SimCLR référence | 500 | 0.8753 | 0.8887 |
| Supervisé 30 époques | 30 | 0.9271 | 0.9270 |

La tête du modèle supervisé obtient une précision de `0.9260`.

![Évolution du SimCLR en fonction du budget](figures/ex2_simclr_budget.png)

Globalement, les performances augmentent avec la durée du pré-entraînement SimCLR.

Le k-NN présente quelques fluctuations au cours de l'entraînement, notamment entre 50 et 100 époques. Les différents checkpoints appartiennent à une même trajectoire de 500 époques avec un taux d'apprentissage décroissant selon un cosinus.

Le checkpoint à 25 époques n'est donc pas directement équivalent à un entraînement prévu pour s'arrêter à cette époque.

Le SimCLR de 30 époques obtient `0.8110` en sonde linéaire, contre `0.7593` pour le checkpoint de référence à 25 époques.

La trajectoire longue atteint finalement `0.8887` à 500 époques, ce qui montre l'importance du budget de calcul pour SimCLR.

---

## 2.2 Comparaison de h et z

| Fraction d'étiquettes | h k-NN | h sonde | z k-NN | z sonde |
|---:|---:|---:|---:|---:|
| 100 % | 0.7800 | 0.8110 | 0.7693 | 0.7612 |
| 10 % | 0.7405 | 0.7744 | 0.7367 | 0.7423 |
| 1 % | 0.6791 | 0.6890 | 0.6876 | 0.6531 |

Pour la sonde linéaire, `h` donne de meilleurs résultats que `z` dans les trois configurations.

Avec 100 % des étiquettes :

```text
h : 81.10 %
z : 76.12 %
```

La tête de projection `z` est optimisée directement par la perte contrastive, alors que `h` conserve davantage d'informations utiles pour une tâche aval.

---

## 2.3 Comparaison du budget SimCLR / supervisé

Un budget égal peut être défini de plusieurs manières.

### Nombre d'époques

Les deux entraînements utilisent 30 époques.

Cette comparaison ne prend cependant pas en compte la quantité réelle de calcul effectuée.

### Nombre d'images traitées

Le supervisé utilise une seule vue de chaque image.

SimCLR génère deux vues augmentées de chaque image. À nombre d'époques égal, le nombre de passages dans l'encodeur est donc plus important.

### Temps GPU

Les temps mesurés sont :

```text
SimCLR 30 époques : 9.9 minutes
Supervisé 30 époques : 4.0 minutes
```

Le rapport est d'environ :

```math
\frac{9.9}{4.0}\approx2.5
```

Dans cette expérience, SimCLR demande donc environ 2.5 fois plus de temps pour le même nombre d'époques.

---

## 2.4 Cas avec peu d'étiquettes

Pour le SimCLR de référence à 500 époques :

| Fraction d'étiquettes | k-NN | Sonde |
|---:|---:|---:|
| 100 % | 0.8753 | 0.8887 |
| 10 % | 0.8576 | 0.8733 |
| 1 % | 0.8088 | 0.8070 |

Le modèle supervisé entraîné avec 10 % des étiquettes obtient :

```text
accuracy de la tête : 0.6456
sonde : 0.6526
```

Avec 10 % des étiquettes, la différence est donc importante :

```text
SimCLR 500 + sonde : 87.33 %
Supervisé 10 % : 65.26 %
```

Même avec seulement 1 % des étiquettes, la sonde sur SimCLR atteint `80.70 %`.

Le pré-entraînement auto-supervisé est donc particulièrement intéressant lorsque le nombre d'images disponibles est important mais que seule une petite partie est annotée.

---

## 2.5 Encodeur aléatoire

L'encodeur aléatoire donne :

```text
k-NN : 39.01 %
sonde : 42.64 %
```

Le hasard sur CIFAR-10 serait proche de 10 %.

Même avec des poids aléatoires, les couches convolutionnelles transforment les images et produisent des caractéristiques liées aux textures, aux formes ou aux couleurs.

Une partie de cette information reste exploitable par un k-NN ou une sonde linéaire, même si l'encodeur n'a pas été entraîné.

---

# Exercice 3

Les six expériences utilisent 10 époques, un batch de 256 et la même graine.

| Expérience | k-NN | Alignement | Uniformité | Perte finale |
|---|---:|---:|---:|---:|
| Référence, τ = 0.2 | **0.7019** | 0.3566 | -3.6965 | 2.6971 |
| τ = 0.05 | 0.6763 | 0.3767 | -3.4433 | 0.7130 |
| τ = 0.5 | 0.6697 | 0.2796 | -3.2921 | 4.6796 |
| τ = 1.0 | 0.6225 | 0.2391 | -2.7925 | 5.4327 |
| Sans ColorJitter | 0.4590 | 0.1596 | -3.8430 | 2.0166 |
| Sans crop | 0.4332 | 0.0202 | -3.9248 | 1.6042 |

---

## 3.1 Effet de la température

La meilleure précision k-NN est obtenue avec :

```text
τ = 0.2
k-NN = 70.19 %
```

Avec une température très faible, les négatifs difficiles reçoivent plus de poids. Cela augmente aussi l'importance des faux négatifs.

À l'inverse, avec une température élevée, les différences de similarité sont moins marquées. À `τ = 1.0`, le k-NN descend à `62.25 %`.

Les pertes finales ne peuvent pas être comparées directement entre deux températures.

Par exemple :

```text
τ = 0.05 : perte = 0.713
τ = 0.2  : perte = 2.697
```

Malgré sa perte plus élevée, `τ = 0.2` donne une meilleure précision k-NN.

La température modifie directement l'échelle des logits, donc la valeur brute de la perte n'est pas comparable entre ces configurations.

---

## 3.2 Effet des augmentations

Sans distorsion de couleur, le k-NN passe de :

```text
70.19 % à 45.90 %
```

Lorsque les couleurs sont peu modifiées entre les deux vues, le réseau peut utiliser les statistiques de couleur comme raccourci pour reconnaître les paires positives, au lieu d'apprendre une représentation plus sémantique.

Sans crop, le résultat baisse encore à :

```text
43.32 %
```

Les deux vues d'une même image deviennent beaucoup trop proches. La tâche contrastive est alors plus facile mais apprend moins d'invariance au cadrage et à la position.

Ces deux configurations ont pourtant des pertes finales plus faibles que la référence.

Une perte contrastive faible ne suffit donc pas pour conclure que la représentation obtenue est meilleure.

---

## 3.3 Entraînement plus long

Ces expériences ont été réalisées sur seulement 10 époques.

Pour savoir si le même classement est conservé après 500 époques, il faudrait répéter chaque configuration sur la même durée et comparer à nouveau les métriques.

Les six runs courts représentent au total :

```text
3.8 + 3.0 + 2.9 + 3.6 + 1.7 + 2.2 = 17.2 minutes
```

Une extrapolation simple à 500 époques donne :

```math
17.2\times50=860\text{ minutes}
```

soit environ `14 h 20` de calcul.

Cette estimation suppose un coût par époque relativement constant.

---

## 3.4 Temps d'une époque

| Expérience | Temps par époque |
|---|---:|
| Référence | 22.0 s |
| τ = 0.05 | 14.4 s |
| τ = 0.5 | 20.3 s |
| τ = 1.0 | 16.8 s |
| Sans couleur | 7.6 s |
| Sans crop | 11.4 s |

La différence la plus forte apparaît lorsque certaines augmentations sont supprimées.

Le run sans distorsion de couleur ne prend que `7.6 s` par époque, contre `22.0 s` pour la référence.

Une partie importante du coût vient donc du chargement et des transformations des données, et pas uniquement du calcul effectué par le GPU.

---

# Exercice 4

CUB-200 contient 200 espèces d'oiseaux.

Le découpage utilisé est :

```text
classes 1 à 80    : entraînement
classes 81 à 100  : validation
classes 101 à 200 : test
```

Les espèces utilisées pour le test sont donc différentes de celles vues pendant l'entraînement.

---

## 4.1 Test des pertes

| Test | Résultat |
|---|---:|
| Triplet aléatoire | 0.35335 |
| Ancres actives | 1.0 |
| Classes séparées | 0.0 |
| ArcFace | 13.42014 |
| Gradient ArcFace fini | True |

Lorsque les classes sont parfaitement séparées, la triplet loss vaut `0`.

Dans ce cas, le positif le plus éloigné reste suffisamment plus proche de l'ancre que le négatif le plus proche. La marge est donc déjà respectée.

---

## 4.2 Résultats Recall@k

| Méthode | Best epoch | R@1 val | R@1 | R@2 | R@4 | R@8 | R@1 train |
|---|---:|---:|---:|---:|---:|---:|---:|
| ImageNet | 0 | 0.8641 | 0.4784 | 0.6055 | **0.7326** | **0.8385** | 0.6098 |
| Triplet | 10 | 0.8607 | 0.4659 | 0.5908 | 0.7110 | 0.8194 | 0.8048 |
| ArcFace | 5 | **0.8691** | **0.4954** | **0.6193** | 0.7301 | 0.8309 | **0.8771** |

Pour Recall@1 :

```text
ImageNet : 47.84 %
Triplet  : 46.59 %
ArcFace  : 49.54 %
```

ArcFace obtient le meilleur Recall@1 et le meilleur Recall@2.

ImageNet reste légèrement meilleur pour Recall@4 et Recall@8.

L'écart entre les méthodes reste donc assez faible, et les représentations ImageNet constituent déjà une baseline forte.

---

## 4.3 Courbes d'entraînement

![Pertes Triplet et ArcFace](figures/ex4_loss.png)

![Recall@1 de validation](figures/ex4_val_recall.png)

![Proportion d'ancres actives du Triplet](figures/ex4_triplet_active.png)

Le meilleur checkpoint Triplet est obtenu à l'époque 10.

Pour ArcFace, le meilleur Recall@1 de validation est obtenu dès l'époque 5.

Après ces points, la perte d'entraînement peut continuer à diminuer alors que le Recall@1 de validation ne progresse plus.

La perte d'entraînement seule ne suffit donc pas pour choisir le meilleur checkpoint.

Pour Triplet, la proportion d'ancres actives diminue au cours de l'entraînement.

Au fur et à mesure que l'espace se structure, davantage de triplets satisfont déjà :

```math
d(a,p)+m<d(a,n)
```

Ils ne contribuent alors plus à la perte.

---

## 4.4 Généralisation aux classes jamais vues

Pour Triplet :

```text
R@1 train : 80.48 %
R@1 val   : 86.07 %
R@1 test  : 46.59 %
```

Pour ArcFace :

```text
R@1 train : 87.71 %
R@1 val   : 86.91 %
R@1 test  : 49.54 %
```

Les performances chutent nettement sur les 100 espèces de test.

Cela montre qu'une représentation très performante sur les classes utilisées pour l'apprentissage ou la sélection du modèle ne garantit pas la même qualité sur de nouvelles catégories.

---

## 4.5 Recouvrement CUB / ImageNet

Un recouvrement entre certaines images ou catégories de CUB et les données de pré-entraînement ImageNet peut biaiser la comparaison.

La baseline ImageNet est directement concernée. Triplet et ArcFace le sont également puisqu'ils utilisent une initialisation pré-entraînée sur ImageNet.

Pour éliminer ce biais, il faudrait utiliser un pré-entraînement dont les données sont garanties sans recouvrement avec CUB, ou effectuer l'évaluation sur un autre ensemble indépendant.

---

# Exercice 5

Les représentations ont été visualisées dans TensorBoard Projector avec UMAP en 2D.

Les mêmes paramètres ont été conservés :

```text
Neighbors = 15
MinDist = 0.1
Color by = label
```

---

## 5.1 CIFAR-10 — encodeur aléatoire

![UMAP CIFAR-10 — encodeur aléatoire](figures/cifar_random.png)

Avec l'encodeur aléatoire, les différentes classes sont fortement mélangées.

Quelques structures locales apparaissent, mais il n'y a pas de séparation nette entre les dix catégories.

La sonde linéaire obtenait `42.64 %`, ce qui est cohérent avec cette représentation encore peu organisée.

---

## 5.2 SimCLR 30 époques

![UMAP CIFAR-10 — SimCLR 30 époques](figures/cifar_simclr-e30.png)

Après 30 époques de SimCLR, plusieurs régions deviennent plus homogènes.

Certaines catégories, notamment plusieurs catégories de véhicules, commencent à être regroupées dans des zones distinctes, même si plusieurs classes restent encore partiellement mélangées.

La sonde linéaire passe de `42.64 %` pour l'encodeur aléatoire à `81.10 %`.

---

## 5.3 SimCLR 500 époques

![UMAP CIFAR-10 — SimCLR 500 époques](figures/cifar_teacher-ep500.png)

Avec 500 époques de pré-entraînement, plusieurs catégories sont encore mieux structurées.

Certaines classes restent proches, mais les voisinages sont globalement plus cohérents.

La sonde linéaire atteint `88.87 %`.

---

## 5.4 Modèle supervisé

![UMAP CIFAR-10 — supervisé](figures/cifar_sup-e30.png)

Le modèle supervisé présente plusieurs groupes bien séparés et atteint la meilleure sonde linéaire avec `92.70 %`.

Les projections complètent donc les métriques numériques : elles permettent de voir directement quelles classes restent mélangées alors qu'une précision globale ne donne pas cette information.

---

## 5.5 CUB — Triplet

![UMAP CUB — Triplet](figures/cub_triplet.png)

Triplet organise les images en plusieurs voisinages d'oiseaux visuellement proches.

Le Recall@1 obtenu sur le test est de `46.59 %`.

---

## 5.6 CUB — ArcFace

![UMAP CUB — ArcFace](figures/cub_arcface.png)

ArcFace obtient :

```text
Recall@1 = 49.54 %
```

contre `46.59 %` pour Triplet.

La différence est faible mais ArcFace place plus souvent un exemple de la bonne espèce en première position.

La comparaison visuelle doit surtout porter sur les voisinages locaux et non sur la taille apparente ou la distance entre les amas.

---

## 5.7 Analyse des cas d'échec

![Échecs Triplet](failures_triplet.png)

![Échecs ArcFace](failures_arcface.png)

Le nombre d'échecs en Recall@1 est :

```text
Triplet : 3171 sur 5924 requêtes
ArcFace : 2997 sur 5924 requêtes
```

Une partie des erreurs concerne des espèces très proches visuellement.

On retrouve par exemple des confusions entre plusieurs `Vireo`, `Warbler`, `Wren` ou `Tern`.

Pour ArcFace, un `Blue headed Vireo` peut par exemple récupérer un `Philadelphia Vireo` ou un `White eyed Vireo` parmi ses premiers voisins.

Ces espèces peuvent différer par des détails assez petits : couleur d'une partie du plumage, forme du bec ou motif autour de l'œil.

Une résolution plus élevée pourrait aider à mieux conserver ces détails.

Le cadrage et la pose peuvent également jouer un rôle. Un recadrage davantage centré sur l'oiseau permettrait de réduire l'influence du fond.

Des augmentations plus variées pourraient aussi améliorer la robustesse aux changements de pose et de cadrage.

Enfin, certaines espèces présentent des différences importantes entre mâles et femelles. Une plus grande diversité des exemples positifs d'une même espèce pourrait limiter ce type d'erreur.

---

## 5.8 Limites de UMAP et t-SNE

UMAP et t-SNE préservent surtout les voisinages locaux.

La distance entre deux amas dans la projection 2D ne représente donc pas directement leur distance dans l'espace original.

La taille d'un amas ne doit pas non plus être interprétée comme une mesure fiable de sa dispersion.

Les projections dépendent également des paramètres choisis.

Elles sont donc surtout utiles ici pour observer les voisinages et les mélanges entre catégories.

---

# Recommandation

Avec un million d'images non annotées et seulement 5 000 images annotées, un pré-entraînement auto-supervisé est intéressant si les images non annotées sont représentatives de la tâche finale.

Il permet d'exploiter l'ensemble du corpus sans devoir annoter manuellement toutes les images. Les 5 000 images annotées peuvent ensuite être utilisées pour entraîner une sonde ou effectuer un fine-tuning.

Les résultats avec peu d'étiquettes montrent l'intérêt de cette approche. Avec seulement 1 % des étiquettes CIFAR-10, la sonde du SimCLR pré-entraîné pendant 500 époques atteint encore `80.70 %`.

Le coût de calcul est cependant plus élevé. Pour 30 époques :

```text
Supervisé : 4.0 min
SimCLR    : 9.9 min
```

Pour un moteur de recherche de produits similaires, je choisirais ArcFace parmi les deux pertes testées.

Sur les classes CUB jamais vues pendant l'entraînement :

```text
ArcFace : 49.54 % de Recall@1
Triplet : 46.59 % de Recall@1
```

Le gain reste néanmoins faible par rapport à la baseline ImageNet, qui atteint `47.84 %`.

Avant de retenir définitivement ArcFace, il serait donc utile de répéter les expériences avec plusieurs graines et plusieurs réglages afin de vérifier la stabilité de cet écart.