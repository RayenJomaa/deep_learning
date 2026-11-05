# CSC8607 - Introduction au Deep Learning

## TP5 - Image Captioning avec RNN et Attention sur ResNet

## Introduction

Dans ce TP, j'ai réalisé un modèle capable de générer automatiquement une description textuelle à partir d'une image. Pour cela, j'ai utilisé ResNet50 pré-entraîné pour extraire les caractéristiques visuelles, des embeddings Word2Vec pour représenter les mots, puis un LSTM avec un mécanisme d'attention spatiale.

J'ai commencé par tester séparément les différentes parties du modèle avant de les assembler et de lancer l'entraînement sur le cluster.

## Exercice 1 - Chargement des données et embeddings

### 1.a. Préparation des images

J'ai utilisé le dataset Flickr30k, qui contient 31 783 images, avec cinq légendes par image. J'ai réparti les données en 25 426 images pour l'entraînement (80 %) et 6 357 pour la validation (20 %).

J'ai appliqué un redimensionnement en 224 x 224, une conversion en tenseurs et une normalisation avec les statistiques ImageNet.

**Q1) Pourquoi faut-il redimensionner toutes les images en 224 x 224 plutôt que de conserver leur résolution d'origine ?**

J'ai choisi cette taille car elle correspond au format utilisé pour l'entraînement de ResNet50 sur ImageNet. Cela permet de garder des dimensions identiques pour toutes les images et de les regrouper facilement en batchs. Le redimensionnement permet aussi de maîtriser la mémoire utilisée et le coût des calculs sur le GPU. Si les images conservaient leurs résolutions d'origine, il serait plus compliqué de les traiter ensemble, et certaines pourraient demander beaucoup plus de ressources que d'autres.

J'ai vérifié le chargement avec un batch de 32 images. La dimension obtenue était bien `(32, 3, 224, 224)`.

### 1.b. Embeddings Word2Vec

Pour la partie textuelle, j'ai construit un vocabulaire à partir des légendes d'entraînement, puis utilisé les embeddings Word2Vec pré-entraînés de dimension 300.

J'ai obtenu un vocabulaire de 18 565 tokens, dont 16 090 ont été retrouvés dans Word2Vec, soit environ 86,7 %. J'ai également vérifié la tokenisation et la reconstruction d'une phrase. Les embeddings pré-entraînés ont été gelés pour conserver leurs représentations initiales.

Les phrases sont limitées à 20 tokens, avec des tokens distincts pour le début, la fin, les mots inconnus et le remplissage. Pour l'entraînement, j'ai utilisé la première légende disponible pour chaque image.

## Exercice 2 - Extraction des caractéristiques et Transfer Learning

J'ai chargé ResNet50 pré-entraîné sur ImageNet et supprimé ses deux dernières couches pour conserver les caractéristiques spatiales de l'image. J'ai ensuite gelé les poids du réseau.

**Q1) Pourquoi est-il important de geler les poids de ResNet50 dans ce TP ?**

La première raison concerne les ressources matérielles. En gelant les poids, je n'ai pas besoin de calculer ni de stocker leurs gradients, ce qui réduit l'utilisation de la mémoire GPU et accélère l'entraînement.

La deuxième raison concerne l'apprentissage. ResNet50 a déjà appris à extraire des caractéristiques visuelles utiles sur ImageNet. Je peux donc réutiliser ces connaissances sans réentraîner tout le réseau. L'entraînement se concentre alors sur les nouveaux modules, notamment l'attention et le LSTM.

**Q2) Quelle est la dimension de sortie pour un batch de 32 images de taille (32, 3, 224, 224) ?**

La sortie de `cnn_features` est de dimension `(32, 2048, 7, 7)`.

Chaque image est donc représentée par 49 régions spatiales, avec 2 048 caractéristiques par région. Nous conservons ces régions pour permettre au module d'attention de sélectionner les parties les plus utiles de l'image.

J'ai vérifié cette dimension avec un batch de test et confirmé que tous les paramètres de ResNet50 étaient bien gelés.

## Exercice 3 - Attention spatiale et LSTM personnalisé

### 3.a. Module d'attention

J'ai implémenté le module d'attention en combinant les caractéristiques de ResNet50 avec l'état caché du LSTM. Le module calcule un score pour chacune des 49 régions de l'image, applique un Softmax, puis utilise ces poids pour construire le vecteur de contexte.

**Q1) À quoi correspond `context_vector` et quel problème du Seq2Seq de base résout-il ?**

Le `context_vector` est un résumé des régions de l'image les plus importantes pour prédire le mot courant, ce qui permet au LSTM d'accéder à des informations visuelles différentes à chaque étape au lieu de dépendre d'un seul vecteur fixe comme dans le Seq2Seq de base.

J'ai vérifié que les poids d'attention avaient la dimension `(2, 7, 7)` et que leur somme était égale à 1 pour chaque image. Le vecteur de contexte obtenu avait bien la dimension `(2, 2048)`.

### 3.b. LSTM avec attention

J'ai ensuite implémenté manuellement le LSTM en utilisant les quatre transformations correspondant aux portes d'entrée, d'oubli, de sortie et à la mémoire candidate.

À chaque pas de temps, le LSTM reçoit l'embedding du mot courant, son état caché précédent et le vecteur de contexte calculé par l'attention.

Pour les tests, j'ai utilisé des embeddings de dimension 300 et un état caché de dimension 256. La sortie obtenue était bien `(2, 5, 256)` pour un batch de deux séquences contenant cinq mots.

J'ai également vérifié que la rétropropagation fonctionnait dans le LSTM et dans le module d'attention.

## Exercice 4 - Modèle global et entraînement

### 4.a. Assemblage du modèle

J'ai assemblé ResNet50, les embeddings Word2Vec, le LSTM avec attention et une dernière couche linéaire permettant de prédire les mots du vocabulaire.

La couche finale utilise 256 caractéristiques en entrée et produit 18 565 scores, correspondant à la taille du vocabulaire.

Avant l'entraînement, j'ai testé le modèle complet sur deux images. J'ai obtenu une sortie de dimension `(2, 9, 18565)` et vérifié que les gradients étaient bien calculés pour l'attention, le LSTM et la couche de sortie, sans modifier les poids de ResNet50.

### 4.b. Entraînement

Après avoir validé un premier test sur un petit batch, j'ai lancé l'entraînement complet sur un GPU du cluster avec Sbatch.

J'ai utilisé les paramètres suivants :

| Paramètre | Valeur |
|---|---|
| Nombre d'époques | 15 |
| Batch size | 32 |
| Optimiseur | Adam |
| Learning rate initial | 0.001 |
| Scheduler | StepLR |
| step_size | 5 |
| gamma | 0.1 |
| Fonction de perte | CrossEntropyLoss |
| Dimension cachée du LSTM | 256 |

J'ai suivi les pertes d'entraînement et de validation ainsi que l'évolution du learning rate dans TensorBoard. J'ai aussi enregistré les légendes générées et les checkpoints du modèle.

L'entraînement s'est terminé correctement après les 15 époques.

### Évolution des pertes

![Loss d'entraînement sur TensorBoard](outputs/tensorboard_train.png)

![Loss de validation sur TensorBoard](outputs/tensorboard_validation.png)


La loss d'entraînement a fortement diminué pendant les premières époques, puis sa diminution est devenue plus lente.

Le tableau suivant présente les résultats obtenus sur les 15 époques :

| Époque | Train Loss | Validation Loss |
|---|---|---|
| 1 | 4.9137 | 4.1278 |
| 2 | 3.8442 | 3.7665 |
| 3 | 3.5007 | 3.6028 |
| 4 | 3.2675 | 3.5154 |
| 5 | 3.0765 | 3.4662 |
| 6 | 2.8412 | 3.4428 |
| **7** | **2.7990** | **3.4391** |
| 8 | 2.7706 | 3.4391 |
| 9 | 2.7450 | 3.4410 |
| 10 | 2.7202 | 3.4427 |
| 11 | 2.6876 | 3.4431 |
| 12 | 2.6842 | 3.4444 |
| 13 | 2.6814 | 3.4447 |
| 14 | 2.6788 | 3.4457 |
| 15 | 2.6762 | 3.4467 |


La loss d'entraînement diminue régulièrement, passant de 4.9137 à 2.6762. La diminution est plus importante pendant les premières époques, puis ralentit progressivement.

La meilleure loss de validation a été obtenue à l'époque 7, avec une valeur de 3.4391.

Pour la validation, la loss atteint sa meilleure valeur de 3.4391 à l'époque 7, avant d'augmenter légèrement jusqu'à 3.4467 à l'époque 15. Le modèle continue donc à progresser sur les données d'entraînement, mais n'améliore plus vraiment ses performances de validation.


J'ai remarqué qu'après cette époque, la loss de validation restait presque stable, alors que celle d'entraînement continuait à diminuer. Le modèle continuait donc à mieux apprendre les exemples d'entraînement, mais cela ne se traduisait plus par une réelle amélioration sur les données de validation. Cela peut indiquer un début de surapprentissage.

J'ai conservé le meilleur modèle dans `checkpoints/best.pt` et le dernier dans `checkpoints/last.pt`. J'ai vérifié que les deux checkpoints pouvaient être rechargés correctement.

### Comparaison des légendes générées aux époques 1 et 10

Pour observer l'évolution des prédictions, j'ai utilisé la même image à différentes époques.

La légende de référence était :

> A little girl has her arms around a little boy standing on a wooden bridge in the woods .

**Prédiction à l'époque 1 :**

> a man in a blue shirt and a blue shirt is sitting on a large

**Prédiction à l'époque 10 :**

> a young girl in a pink shirt and blue jeans is walking down a path .

À l'époque 1, la phrase était encore peu cohérente. Le modèle répétait certains mots, notamment "a blue shirt", et la phrase semblait inachevée.

À l'époque 10, j'ai observé une nette amélioration de la syntaxe. La phrase est complète, plus naturelle et décrit une scène plausible. Le modèle a également commencé à identifier certains éléments de l'image, comme la présence d'une jeune fille.

Cependant, la description reste imparfaite. Il ne mentionne ni le petit garçon ni le pont en bois et ne décrit pas correctement l'interaction entre les deux enfants.

J'ai également regardé la prédiction de l'époque 15 :

> a girl in a pink shirt and a pink shirt is walking through a forest path .

Cette dernière prédiction mentionne un environnement forestier, ce qui est plus proche de la référence, mais la répétition de "a pink shirt" est réapparue.

Je constate donc que les légendes se sont globalement améliorées entre les époques 1 et 10, surtout au niveau de la syntaxe. En revanche, une phrase grammaticalement correcte ne signifie pas forcément que son contenu décrit fidèlement l'image.

### Impact du scheduler StepLR

![Learning rate sur TensorBoard](outputs/tensorboard_lr.png)

J'ai utilisé `StepLR(step_size=5, gamma=0.1)` pour réduire progressivement le learning rate pendant l'entraînement.


La courbe TensorBoard confirme que le scheduler StepLR a correctement diminué le learning rate. Celui-ci passe de 0.001 à 0.0001 après l'époque 5, puis à 0.00001 après l'époque 10.

Ces réductions permettent de diminuer l'amplitude des mises à jour des poids en fin d'entraînement. Dans mes résultats, la loss de validation se stabilise autour de 3.44 après la première réduction.

J'ai vérifié ces changements directement dans les logs d'entraînement.

**Que se passerait-il si le learning rate restait constant à 0.001 jusqu'à la fin ?**

Si je gardais un learning rate de 0.001 pendant les dernières époques, les mises à jour des poids resteraient relativement importantes, même lorsque le modèle commence à converger. Il risquerait alors d'osciller autour d'une bonne solution au lieu d'affiner progressivement ses paramètres. La loss pourrait donc devenir moins stable ou avoir plus de difficulté à diminuer.

En réduisant le learning rate, je permets au modèle de faire des ajustements plus petits en fin d'entraînement.

**Pourquoi cette réduction est-elle particulièrement utile avec Adam ou les optimiseurs basés sur le momentum et RMSprop ?**

Ces optimiseurs utilisent des moyennes des gradients passés pour calculer les mises à jour. Cela facilite l'apprentissage, mais ne supprime pas le risque de faire des mises à jour trop importantes lorsque le modèle approche d'une bonne solution.

En diminuant le learning rate, les corrections deviennent plus petites et l'optimisation peut se stabiliser plus facilement.

Dans mes résultats, la validation loss est passée de 3.4662 à l'époque 5 à 3.4428 à l'époque 6, juste après la première réduction du learning rate. Elle est ensuite restée proche de 3.44 jusqu'à la fin.

Ces résultats montrent que l'entraînement s'est stabilisé, même si je ne peux pas affirmer que cette amélioration est uniquement due au scheduler sans comparer avec un entraînement utilisant un learning rate constant.

## Conclusion

Ce TP m'a permis de construire et d'entraîner un modèle complet d'Image Captioning en combinant ResNet50, Word2Vec, un LSTM personnalisé et un mécanisme d'attention.

J'ai validé progressivement les différentes parties du modèle avant de lancer les 15 époques sur le cluster. La meilleure loss de validation obtenue est de 3.4391 à l'époque 7.

Les résultats montrent que le modèle apprend assez rapidement à produire des phrases grammaticalement cohérentes. En revanche, il a encore des difficultés à identifier précisément tous les éléments présents dans l'image et leurs relations.

J'ai surtout constaté que la diminution de la loss ne garantit pas toujours une amélioration visible des légendes. Le mécanisme d'attention apporte au modèle la possibilité de se concentrer sur différentes régions, mais un entraînement supplémentaire ou des améliorations du décodage pourraient être nécessaires pour obtenir des descriptions plus précises.
