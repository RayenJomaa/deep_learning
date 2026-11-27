# TP6 - Accélérer un ResNet

**CSC8607 - Introduction au Deep Learning**  
**Mohamed Rayen Jomaa**

---


# Exercice 0 - Mise en place

## 1. Vérification de l'environnement

La vérification initiale a donné :

```text
Machine        : arcadia-slurm-node-2
Python         : 3.10.21
torch          : 2.14.1+cu130 (CUDA 13.0)
torchvision    : 0.29.2+cu132
torchao        : 0.18.0
CPU alloués    : 4 (x86_64)
Drapeaux CPU   : avx512f, avx512_vnni, avx512_bf16
gcc            : /usr/bin/gcc
GPU            : NVIDIA H100 NVL MIG 1g.12gb
Mémoire GPU    : 11008 Mio au total, 10898 Mio libres
bf16 supporté  : True
Données raw    : 12894 images train, 500 images val
Données small  : 12894 images train, 500 images val
Poids ResNet-50 pré-entraînés : OK
```

L'environnement contient donc toutes les fonctionnalités nécessaires au TP, notamment le support du `bf16`. Les drapeaux `AVX512_VNNI` et `AVX512_BF16` seront également intéressants pour la partie quantification CPU.

## 2. Conséquence des 4 CPU sur le chargement

Avec seulement 4 CPU pour alimenter le GPU, je m'attends à ce que le chargement des images puisse devenir un goulot d'étranglement.

Le décodage JPEG, les transformations et la préparation des batchs sont effectués côté CPU. Si ces opérations ne sont pas assez rapides, le GPU doit attendre les données au lieu de calculer. Il faudra donc vérifier l'effet de `num_workers`, de `pin_memory` et du pré-redimensionnement des images.

---

# Exercice 1 - Mesure de référence

Les mesures de référence finales ont été effectuées sur un **NVIDIA H100 NVL complet**, avec MIG désactivé.

## 1. Débit et mémoire de référence

| Configuration | Données | Batch | Débit | Pic mémoire | Temps époque |
|---|---|---:|---:|---:|---:|
| `ref-synth` | synthétiques | 64 | **738.2 img/s** | **5.95 Go** | - |
| `ref-raw` | images `raw`, 3 workers | 64 | **723.2 img/s** | **5.95 Go** | **20.6 s** |

Les deux mesures sont très stables :

- `ref-synth` : 737.6 à 739.4 img/s ;
- `ref-raw` : 721.6 à 723.3 img/s.

Cette faible dispersion donne une bonne référence pour comparer les optimisations suivantes.

## 2. Estimation du pic mémoire

Le ResNet-50 utilisé contient environ **23.5 millions de paramètres**.

Pour AdamW en fp32, on compte approximativement 16 octets par paramètre pour les poids, gradients et états de l'optimiseur :

```math
23.5 \times 10^6 \times 16
\approx 376 \text{ Mo}
```

Les activations représentent environ 84 Mo par image. Pour un batch de 64 :

```math
64 \times 84
= 5376 \text{ Mo}
```

On obtient donc :

```math
376 + 5376
= 5752 \text{ Mo}
\approx 5.75 \text{ Go}
```

Le pic mesuré est de **5.95 Go**, soit seulement environ 0.20 Go de plus que l'estimation.

L'écart est faible et peut s'expliquer par les buffers temporaires utilisés par CUDA/cuDNN, les allocations intermédiaires et l'overhead de PyTorch.

## 3. Mesure asynchrone

La mesure `ref-async` donne :

```text
retour de l'appel : 13.3 ms
fin réelle du pas : 86.2 ms
```

Sans synchronisation, on pourrait donc croire que le pas dure seulement 13.3 ms alors qu'il faut réellement 86.2 ms pour finir les calculs.

Cela vient du fonctionnement asynchrone de CUDA : Python récupère la main dès que les opérations sont envoyées au GPU. Il faut donc appeler `torch.cuda.synchronize()` avant d'arrêter le chronomètre si l'on veut mesurer le vrai temps GPU.

Ici, l'erreur serait particulièrement importante : le temps apparent est environ **6.5 fois plus petit** que le temps réel.

## 4. Batch maximal en fp32

Le résultat obtenu est :

```text
batch maximal fp32 = 1128
```

Le cours annonçait un batch de l'ordre de 120, mais cette estimation concernait une instance MIG d'environ 11–12 Go.

Nos mesures finales ont été réalisées sur un **H100 complet avec environ 95.8 Go de VRAM**. Il est donc normal que le batch maximal soit beaucoup plus grand.

Cette différence de configuration matérielle avait été signalée à l'enseignant, qui a confirmé que le TP pouvait être réalisé sur le H100 complet et que les questions liées au batch maximal donneraient forcément des valeurs différentes.

## 5. `raw` contre `synthetic`

Le débit passe de :

```text
738.2 img/s → 723.2 img/s
```

Le chargement réel atteint donc :

```math
\frac{723.2}{738.2} \times 100
\approx 98.0\%
```

du débit synthétique.

Avec 3 workers, le chargement des images ne pénalise donc que légèrement l'entraînement fp32 à ce stade. Il faudra cependant vérifier si cette conclusion reste vraie lorsque le calcul GPU sera fortement accéléré.

---

# Exercice 2 - Chargement des données et profilage

## 1. Effet des workers, de `pin_memory` et de la source

| Configuration | Workers | `pin_memory` | Débit |
|---|---:|---:|---:|
| `raw-w0` | 0 | oui | **204.7 img/s** |
| `raw-w1` | 1 | oui | **296.0 img/s** |
| `raw-w2` | 2 | oui | **555.7 img/s** |
| `raw-w3` | 3 | oui | **725.6 img/s** |
| `raw-w3-nopin` | 3 | non | **651.3 img/s** |
| `small-w0` | 0 | oui | **289.7 img/s** |
| `small-w3` | 3 | oui | **709.3 img/s** |

## 2. Influence du nombre de workers

Sur les images `raw`, le débit augmente fortement :

```text
0 worker : 204.7 img/s
1 worker : 296.0 img/s
2 workers : 555.7 img/s
3 workers : 725.6 img/s
```

Les workers permettent de préparer plusieurs batchs en parallèle pendant que le GPU travaille.

Avec `--cpus-per-task=4`, il n'est pas raisonnable de dépasser 3 workers utiles : il faut garder un CPU pour le processus principal, tandis que les autres peuvent être utilisés par les processus du `DataLoader`.

Avec 3 workers, on revient presque au débit synthétique de 738.2 img/s.

## 3. Effet de `pin_memory`

Avec 3 workers :

```text
avec pin_memory    : 725.6 img/s
sans pin_memory    : 651.3 img/s
```

Le gain est :

```math
\frac{725.6}{651.3}
\approx 1.114
```

soit environ **+11.4 %**.

`pin_memory` place les batchs CPU dans une mémoire paginée verrouillée, ce qui facilite et accélère les transferts CPU → GPU, notamment lorsqu'ils sont associés à `non_blocking=True`.

## 4. Images `raw` et `small`

Avec 0 worker :

```text
raw   : 204.7 img/s
small : 289.7 img/s
```

Le gain est d'environ :

```math
\frac{289.7}{204.7}
\approx 1.42
```

soit **+41 %**.

La version `small` contient des JPEG déjà redimensionnés à 256 pixels sur le petit côté. Le CPU a donc moins de données à décoder et à redimensionner.

Le modèle reçoit toujours des tenseurs de taille finale `224 × 224`. Les entrées ne sont cependant pas nécessairement identiques pixel par pixel : le pré-redimensionnement peut légèrement modifier les pixels et les transformations aléatoires de l'entraînement.

Avec 3 workers, la différence devient beaucoup moins importante :

```text
raw-w3   : 725.6 img/s
small-w3 : 709.3 img/s
```

Une fois le chargement suffisamment parallélisé, le temps de calcul GPU redevient dominant et le gain apporté par `small` devient peu visible dans cette configuration fp32.

## 5. Estimation du temps de décodage

On utilise :

```math
\frac{1}{D_{w0}}
\approx t_d + \frac{1}{D_{synth}}
```

avec :

```text
D_synth = 738.2 img/s
```

### Images `raw`

```math
t_{d,raw}
\approx
\frac{1}{204.7} - \frac{1}{738.2}
\approx 3.53 \text{ ms/image}
```

Un worker peut donc fournir environ :

```math
\frac{1}{0.00353}
\approx 283 \text{ images/s}
```

Trois workers donnent un ordre de grandeur de :

```math
3 \times 283
\approx 850 \text{ images/s}
```

### Images `small`

```math
t_{d,small}
\approx
\frac{1}{289.7} - \frac{1}{738.2}
\approx 2.10 \text{ ms/image}
```

Un worker peut donc fournir environ :

```math
\frac{1}{0.00210}
\approx 477 \text{ images/s}
```

Avec trois workers :

```math
3 \times 477
\approx 1430 \text{ images/s}
```

Dans cette estimation simple, 3 workers commencent donc à ne plus suffire au-delà d'environ **850 img/s pour `raw`** et **1430 img/s pour `small`**.

## 6. Analyse des traces Perfetto

### `raw-w3`

![Trace Perfetto raw-w3](figures/capture_raw.png)

La trace montre que l'événement `MultiProcessingDataLoaderIter.__next__` reste court et que le stream CUDA contient des kernels presque continuellement.

Il y a très peu de périodes pendant lesquelles le GPU reste complètement inactif. Dans cette configuration, le profil est donc principalement **limité par le calcul GPU**, et non par les données.

### `small-w3`

![Trace Perfetto small-w3](figures/capture_small.png)

La conclusion est similaire avec `small-w3`. L'attente du DataLoader est faible et les kernels de convolution s'enchaînent sur le stream CUDA.

La configuration est donc elle aussi principalement **limitée par le calcul**.

Les traces confirment les mesures précédentes : avec 3 workers, le pipeline de données suffit à alimenter le GPU en fp32.

## 7. Fraction du débit synthétique

La meilleure configuration de chargement mesurée est `raw-w3` :

```text
raw-w3    = 725.6 img/s
ref-synth = 738.2 img/s
```

Donc :

```math
\frac{725.6}{738.2}
\approx 0.983
```

soit **98.3 % du débit synthétique**.

Le pipeline d'entrée est donc presque totalement masqué dans cette configuration.

---

# Exercice 3 - Précision mixte, `channels_last` et `torch.compile`

## 1. Mesures

### Données synthétiques

| Configuration | Débit | Pic mémoire | Compilation |
|---|---:|---:|---:|
| fp32 | 737.0 img/s | 5.95 Go | - |
| TF32 | 1682.3 img/s | 5.93 Go | - |
| bf16 | 1995.7 img/s | 3.29 Go | - |
| bf16 + `channels_last` | 2671.9 img/s | 3.29 Go | - |
| bf16 + `channels_last` + `compile` | **4350.3 img/s** | **3.07 Go** | **41.8 s** |

### Données réelles

| Configuration | Données | Workers | Débit | Pic mémoire | Compilation |
|---|---|---:|---:|---:|---:|
| bf16 + CL | raw | 1 | 306.7 | 3.29 Go | - |
| bf16 + CL + compile | raw | 1 | 287.9 | 3.07 Go | 5.5 s |
| bf16 + CL | raw | 3 | 1634.1 | 3.29 Go | - |
| bf16 + CL + compile | raw | 3 | 3045.3 | 3.07 Go | 3.7 s |
| bf16 + CL | small | 1 | 480.4 | 3.29 Go | - |
| bf16 + CL + compile | small | 1 | 486.8 | 3.07 Go | 3.3 s |
| bf16 + CL | small | 3 | 1932.0 | 3.29 Go | - |
| bf16 + CL + compile | small | 3 | **4243.3** | **3.07 Go** | 3.7 s |

## 2. Répétabilité de la référence fp32

Les deux mesures équivalentes sont :

```text
ref-synth       : 738.2 img/s
fp32-synthetic  : 737.0 img/s
```

L'écart relatif vaut :

```math
\frac{|738.2 - 737.0|}{738.2}
\times 100
\approx 0.16\%
```

L'écart est extrêmement faible. Les mesures sont donc assez stables pour que les gains observés ensuite, souvent de plusieurs dizaines de pourcents ou plus, soient clairement significatifs.

## 3. Gains successifs

Les gains obtenus sont :

| Étape | Débit | Gain par rapport à l'étape précédente |
|---|---:|---:|
| fp32 | 737.0 | ×1 |
| TF32 | 1682.3 | **×2.28** |
| bf16 | 1995.7 | **×1.19** |
| bf16 + CL | 2671.9 | **×1.34** |
| bf16 + CL + compile | 4350.3 | **×1.63** |

Au total :

```math
\frac{4350.3}{737.0}
\approx 5.90
```

La meilleure configuration synthétique est donc environ **5.9 fois plus rapide** que la référence fp32 pure.

### TF32

TF32 permet aux convolutions et produits matriciels fp32 d'utiliser les Tensor Cores. Cela explique le premier gros saut de performance, de 737.0 à 1682.3 img/s.

### bf16

Le `bf16` utilise lui aussi efficacement les Tensor Cores tout en divisant par deux la taille des activations par rapport au fp32. Le trafic mémoire diminue et le pic mémoire passe de 5.95 à 3.29 Go.

### `channels_last`

Le format `channels_last` donne une disposition mémoire mieux adaptée aux convolutions optimisées et aux Tensor Cores. Le débit augmente encore de 1995.7 à 2671.9 img/s.

### `torch.compile`

Enfin, `torch.compile` permet notamment de réduire les surcoûts Python et de fusionner certaines opérations. Le débit atteint 4350.3 img/s.

## 4. Calcul GPU contre chargement des données

Sans compilation, le débit synthétique `bf16 + channels_last` vaut :

```text
2671.9 img/s
```

Avec un seul worker :

```text
raw   : 306.7 img/s
small : 480.4 img/s
```

Le GPU est donc très fortement limité par l'entrée des données.

Dans ce cas, compiler le modèle ne sert pratiquement à rien :

```text
raw, 1 worker :
306.7 → 287.9 img/s

small, 1 worker :
480.4 → 486.8 img/s
```

Cela illustre directement la loi d'Amdahl : accélérer une partie qui n'est plus le goulot d'étranglement ne réduit presque pas le temps global.

Avec 3 workers, la situation change :

```text
bf16-cl raw :
1634.1 img/s

bf16-cl-compile raw :
3045.3 img/s

bf16-cl small :
1932.0 img/s

bf16-cl-compile small :
4243.3 img/s
```

La version `small + 3 workers + compile` atteint :

```math
\frac{4243.3}{4350.3}
\approx 97.5\%
```

du débit synthétique compilé.

Notre estimation de l'exercice 2 permettait déjà de prévoir que l'accélération du GPU finirait par rendre le chargement critique.

La dispersion est également informative. Avec un worker sur `raw`, on observe par exemple :

```text
220.0 à 319.5 img/s
```

La préparation des JPEG d'origine est donc sensible aux variations de charge CPU. La version `small-w1` est beaucoup plus stable :

```text
468.3 à 488.2 img/s
```

Le pré-redimensionnement réduit donc à la fois le coût et la variabilité du chargement.

## 5. Nombre de workers pour un H100 complet

Le sujet indique qu'un MIG `1g.12gb` représente environ un septième des multiprocesseurs d'un H100 complet.

Un raisonnement simple à partir d'une configuration de 3 workers sur MIG donnerait donc :

```math
3 \times 7 \approx 21 \text{ workers}
```

pour alimenter un H100 entier au même rythme relatif.

Une estimation plus fine avec nos temps de décodage et le meilleur débit synthétique de 4350 img/s donne :

```text
raw   : 4350 / 283 ≈ 16 workers
small : 4350 / 477 ≈ 10 workers
```

L'ordre de grandeur est donc d'une dizaine à une vingtaine de workers selon la source des images.

Un nœud `arcadia` dispose de 30 cœurs CPU. Il devrait donc pouvoir fournir suffisamment de workers, à condition de ne pas saturer les ressources avec d'autres traitements.

## 6. Coût et amortissement de `torch.compile`

Les cinq compilations mesurées valent :

```text
synthetic       : 41.8 s
raw-w1          : 5.5 s
raw-w3          : 3.7 s
small-w1        : 3.3 s
small-w3        : 3.7 s
```

La toute première compilation est beaucoup plus coûteuse. Les compilations suivantes réutilisent une partie du cache d'Inductor, ce qui explique leur forte diminution.

Sur les données synthétiques :

```text
bf16-cl          : 2671.9 img/s
bf16-cl-compile  : 4350.3 img/s
```

Pour un batch de 64 :

```math
t_{sans}
=
\frac{64}{2671.9}
\approx 23.95 \text{ ms}
```

```math
t_{compile}
=
\frac{64}{4350.3}
\approx 14.71 \text{ ms}
```

Le gain par itération est donc d'environ :

```math
23.95 - 14.71
\approx 9.24 \text{ ms}
```

Sans cache, avec 41.8 s de compilation :

```math
\frac{41.8}{0.00924}
\approx 4520 \text{ itérations}
```

seraient nécessaires pour amortir la compilation.

Avec un cache déjà chaud, pour un coût de l'ordre de 3.3 à 5.5 s :

```text
3.3 s → environ 357 itérations
3.7 s → environ 400 itérations
5.5 s → environ 595 itérations
```

Deux époques représentent `2 × 201 = 402` pas. Avec un cache chaud, on est donc autour du seuil d'amortissement. Sans cache, la compilation n'est clairement pas amortie sur seulement deux époques.

L'entraînement réel confirme ce coût important : la première époque dure 45.8 s alors que la suivante ne dure plus que 9.1 s.

## 7. Batch maximal en bf16

Les résultats sont :

```text
fp32 : 1128
bf16 : 2200
```

Le rapport vaut :

```math
\frac{2200}{1128}
\approx 1.95
```

On est donc très proche d'un facteur 2.

C'est cohérent avec le cours : en bf16, les activations occupent environ deux fois moins de mémoire qu'en fp32. Le facteur n'est pas exactement 2 car certaines structures restent en fp32 et il existe d'autres allocations indépendantes de la précision.

Les valeurs absolues sont grandes parce que ces expériences ont été réalisées sur le H100 complet et non sur le MIG de 11 Go.

## 8. Entraînement de deux époques

| Époque | Temps | Débit | Top-1 validation |
|---|---:|---:|---:|
| 0 | **45.8 s** | 280.9 img/s | **98.8 %** |
| 1 | **9.1 s** | 1407.8 img/s | **99.4 %** |

La première époque est nettement plus lente car `torch.compile` compile le graphe lors de ses premières exécutions. À la deuxième époque, cette compilation est déjà terminée et l'entraînement se trouve en régime établi.

La référence `ref-raw` prenait 20.6 s par époque.

Le facteur d'accélération sur la deuxième époque est donc :

```math
\frac{20.6}{9.1}
\approx 2.26
```

La configuration finale est donc environ **2.26 fois plus rapide** que la référence sur une époque stabilisée.

Le meilleur top-1 atteint **99.4 %**.

---

# Exercice 4 - Entraînement multi-GPU avec DDP

Les expériences DDP utilisent deux GPU NVIDIA L4 situés sur deux nœuds distincts.

## 1. Transport NCCL et réseau

Le log NCCL indique :

```text
NET/IB : No device found.
NET/Socket : Using ens18
Using network Socket
```

NCCL utilise donc le transport **Socket/TCP**, et non InfiniBand.

L'all-reduce de 102 Mo donne :

```text
temps                : 879.3 ms
débit algorithmique  : 0.12 Go/s
débit par lien       : 0.12 Go/s
```

Conversion en Gbit/s :

```math
0.12 \times 8
=
0.96 \text{ Gbit/s}
```

Le lien se comporte donc comme un réseau de l'ordre de **1 Gbit/s**.

Pour un entraînement distribué moderne, ce débit est faible par rapport aux performances des GPU, ce qui laisse prévoir un coût de communication important.

## 2. Performances DDP

Le test de communication constitue la mesure A. Les mesures d'entraînement B à F sont :

| Configuration | GPU | Accum. | Batch effectif | Temps/pas | Débit | Speedup | Efficacité |
|---|---:|---:|---:|---:|---:|---:|---:|
| `l4-x1` | 1 | 1 | 64 | 137.6 ms | 465.1 img/s | 1.00 | 100 % |
| `l4-x2` | 2 | 1 | 128 | 865.6 ms | 147.9 img/s | 0.318 | 15.9 % |
| `l4-x2-bf16hook` | 2 | 1 | 128 | 463.2 ms | 276.3 img/s | 0.594 | 29.7 % |
| `l4-x1-accum8` | 1 | 8 | 512 | 1044.2 ms | 490.3 img/s | 1.00 | 100 % |
| `l4-x2-accum8-bf16hook` | 2 | 8 | 1024 | 1365.0 ms | 750.2 img/s | **1.53** | **76.5 %** |

Sans accumulation ni compression, ajouter un deuxième GPU rend l'entraînement beaucoup plus lent :

```text
465.1 img/s → 147.9 img/s
```

Le coût du réseau est donc supérieur au bénéfice apporté par le deuxième GPU.

Avec accumulation et compression bf16, le DDP devient réellement intéressant :

```text
490.3 img/s → 750.2 img/s
```

## 3. Estimation du coût de communication

Le modèle à 10 classes contient environ 94 Mo de gradients fp32.

Le microbenchmark donne 879.3 ms pour 102 Mo. On estime donc :

```math
t_c
\approx
879.3 \times \frac{94}{102}
\approx 810.3 \text{ ms}
```

Sur un seul GPU :

```text
t1 = 137.6 ms
```

### Aucun recouvrement

```math
t_1 + t_c
=
137.6 + 810.3
=
947.9 \text{ ms}
```

### Recouvrement parfait

```math
\max(t_1,t_c)
=
810.3 \text{ ms}
```

La mesure réelle avec deux GPU est :

```text
865.6 ms
```

Elle se situe bien entre ces deux cas.

La quantité cachée par le recouvrement vaut approximativement :

```math
947.9 - 865.6
=
82.3 \text{ ms}
```

DDP parvient donc à recouvrir environ **82 ms** de communication avec du calcul, mais cela ne suffit pas pour masquer les ~810 ms de communication totale.

## 4. Effet du `bf16-hook`

Sans compression :

```text
865.6 ms/pas
147.9 img/s
```

Avec `--bf16-hook` :

```text
463.2 ms/pas
276.3 img/s
```

La compression bf16 réduit approximativement par deux le volume des gradients envoyé sur le réseau. Sur un réseau aussi lent, l'effet est donc très important.

Le prix à payer est numérique : les gradients sont communiqués avec moins de précision. Cela peut introduire des erreurs d'arrondi et éventuellement affecter la convergence lors d'un vrai entraînement long.

## 5. Accumulation et modèle de temps

La loi d'Amdahl classique ne suffit pas ici car le deuxième GPU n'exécute pas simplement une partie parallèle d'un travail fixe : DDP ajoute une communication collective qui n'existe pas dans l'exécution mono-GPU.

Avec accumulation, on effectue plusieurs micro-batchs localement avant de communiquer.

Pour `accum=8` :

```math
8t_1
=
8 \times 137.6
=
1100.8 \text{ ms}
```

Le `bf16-hook` divise approximativement le coût de communication par deux :

```math
t_{c,bf16}
\approx
\frac{810.3}{2}
=
405.2 \text{ ms}
```

Avec le recouvrement estimé précédemment :

```math
T_2
\approx
8t_1 + t_{c,bf16} - t_{rec}
```

```math
T_2
\approx
1100.8 + 405.2 - 82.3
\approx
1423.7 \text{ ms}
```

La mesure réelle est :

```text
1365.0 ms
```

La prédiction est donc assez proche, avec un écart d'environ 4 %. Le modèle simple capture correctement l'ordre de grandeur.

## 6. Quand le DDP devient-il rentable ?

Le DDP multi-nœuds devient rentable lorsque la quantité de calcul effectuée entre deux communications est suffisamment grande devant le coût de l'all-reduce.

Deux leviers fonctionnent particulièrement bien ici :

**Accumulation de gradients.**  
On communique une seule fois après plusieurs micro-batchs. Le coût réseau est amorti sur davantage de calcul. En contrepartie, le batch effectif augmente fortement et il y a moins de mises à jour de l'optimiseur.

**Compression bf16 des gradients.**  
Elle réduit approximativement par deux le volume échangé. En contrepartie, on accepte une perte de précision sur les gradients communiqués.

Un réseau plus rapide serait évidemment une autre solution, mais ce n'est pas un paramètre que l'on peut modifier au niveau du script d'entraînement.

## 7. Batch effectif et learning rate

Le batch effectif passe de 64 sur un GPU à :

```text
128 avec 2 GPU
1024 avec 2 GPU et accumulation ×8
```

Pour **SGD**, une règle courante est le *linear scaling* : si le batch est multiplié par `k`, le learning rate peut être multiplié approximativement par `k`, généralement avec un warm-up.

Par rapport au batch 64 :

```text
batch 128  → LR ≈ ×2
batch 1024 → LR ≈ ×16
```

Pour **AdamW**, j'utiliserais un ajustement plus prudent. Une règle de type racine carrée est souvent plus stable comme point de départ :

```text
batch 128  → LR ≈ ×√2
batch 1024 → LR ≈ ×4
```

Dans un vrai entraînement, ces règles restent des heuristiques : le learning rate doit être validé expérimentalement, surtout lorsque le batch augmente jusqu'à 1024.

## 8. Graines, `DistributedSampler` et `no_sync`

Tous les processus commencent avec la même graine pour que l'initialisation du modèle soit identique. DDP synchronise également les paramètres, donc tous les rangs doivent entraîner la même version du réseau.

En revanche, les données doivent être différentes sur chaque rang. Sinon, plusieurs GPU calculeraient les gradients sur les mêmes exemples et une partie du calcul serait inutile.

`DistributedSampler` assure cette répartition.

`sampler.set_epoch(epoch)` est nécessaire pour changer le shuffle à chaque époque. Sans cet appel, chaque processus répéterait le même ordre de données d'une époque à l'autre.

Enfin, pendant l'accumulation, `model.no_sync()` évite l'all-reduce sur les premiers micro-batchs. Sans lui, DDP communiquerait les gradients huit fois au lieu d'une, ce qui supprimerait presque tout l'intérêt de l'accumulation sur notre réseau lent.

---

# Exercice 5 - Quantification int8 sur CPU

## 1. Résultats avec 200 images de calibration

| Variante | Taille | Latence | Premier appel | Top-1 |
|---|---:|---:|---:|---:|
| fp32 eager | 94.3 Mo | 39.34 ms | 0.0 s | 99.4 % |
| fp32 compilé | 94.3 Mo | 30.69 ms | 49.6 s | 99.4 % |
| bf16 compilé | 47.2 Mo | 11.77 ms | 5.1 s | 99.4 % |
| int8 compilé | **23.9 Mo** | **7.61 ms** | 2.8 s | **99.4 %** |

L'int8 est ici la meilleure variante pour l'inférence CPU : il réduit à la fois la taille du modèle et la latence sans perte de top-1 mesurée.

## 2. Rapport de taille fp32/int8

Le rapport vaut :

```math
\frac{94.3}{23.9}
\approx 3.95
```

Il est donc très proche de 4, mais pas exactement égal à 4.

Les poids principaux passent bien de 32 bits à 8 bits, mais le graphe contient également d'autres tenseurs : biais, échelles et paramètres nécessaires à la quantification. Tous les octets du modèle ne sont donc pas simplement divisés par quatre.

Il ne faut pas mesurer directement le `state_dict` du modèle après `convert_pt2e`, car ce modèle conserve encore certains anciens poids fp32 qui ne sont plus utilisés par le graphe quantifié. La fonction `weights_mb` compte uniquement les tenseurs effectivement référencés par les nœuds `get_attr` du graphe.

## 3. Comparaison des latences

La référence équitable pour l'int8 est le **fp32 compilé**, puisque l'int8 utilise lui aussi `torch.compile`.

Comparer directement à `fp32-eager` mélangerait deux effets :

1. le gain de compilation ;
2. le gain de quantification.

Avec le même mode compilé :

```math
\frac{30.69}{7.61}
\approx 4.03
```

L'int8 est donc environ **4.0 fois plus rapide** que le fp32 compilé.

Le bf16 apporte également :

```math
\frac{30.69}{11.77}
\approx 2.61
```

soit un gain d'environ **×2.6**.

Ces gains sont cohérents avec les capacités CPU observées à l'exercice 0, notamment `AVX512_VNNI` pour les calculs entiers et `AVX512_BF16` pour le bf16.

## 4. Perte de précision et calibration

Avec 200 images de calibration :

```text
top-1 int8      = 0.994
top-1 fp32      = 0.994
accord_fp32     = 1.000
écart logits    = 0.0906
```

Il n'y a donc aucune perte de top-1 sur les 500 images de validation, et toutes les prédictions de classes sont identiques au fp32.

Cependant, le top-1 ne suffit pas pour conclure que les modèles sont identiques. Les logits ont changé.

Avec seulement 10 images de calibration :

```text
top-1           = 0.994
accord_fp32     = 1.000
écart logits    = 0.1014
```

Avec 200 images :

```text
écart logits    = 0.0906
```

La différence est faible mais visible. Une meilleure calibration produit des valeurs quantifiées plus proches du modèle fp32, même lorsque cela ne change encore aucune classe prédite.

Le rôle de la calibration est d'observer des activations représentatives afin de choisir de bonnes échelles et intervalles de quantification.

## 5. Effet du nombre de threads

### fp32 compilé

```text
1 thread  : 72.64 ms
4 threads : 30.69 ms
```

Gain :

```math
\frac{72.64}{30.69}
\approx 2.37
```

### int8

```text
1 thread  : 23.45 ms
4 threads : 7.61 ms
```

Gain :

```math
\frac{23.45}{7.61}
\approx 3.08
```

Le passage de 1 à 4 threads améliore donc nettement les performances, mais l'accélération n'est pas proportionnelle à 4.

Pour un déploiement, augmenter le nombre de threads réduit la latence d'une requête, mais utilise davantage de ressources CPU. Selon le nombre de requêtes simultanées, plusieurs inférences mono-thread peuvent parfois être préférables à une seule inférence utilisant tous les cœurs. Il faut donc choisir ce paramètre en fonction du service visé.

## 6. Pourquoi la quantification dynamique serait peu utile

ResNet-50 est principalement composé de couches convolutionnelles.

La quantification dynamique est surtout intéressante lorsque le coût principal vient de couches `Linear` ou similaires : les poids restent quantifiés et les activations sont quantifiées à l'exécution.

Ici, la majorité du calcul est réalisée dans les convolutions. Une quantification statique PTQ, avec calibration des activations, permet d'optimiser directement ces opérations. Une quantification dynamique apporterait donc beaucoup moins de bénéfice sur ce réseau.

---

# Synthèse finale

## 1. Évolution des performances

Les configurations principales peuvent être résumées ainsi :

| Étape | Matériel | Données | Débit / latence | Pic mémoire | Temps époque |
|---|---|---|---:|---:|---:|
| Référence fp32 | H100 NVL | raw | 723.2 img/s | 5.95 Go | 20.6 s |
| fp32 synthétique | H100 NVL | synth. | 737.0 img/s | 5.95 Go | - |
| TF32 | H100 NVL | synth. | 1682.3 img/s | 5.93 Go | - |
| bf16 | H100 NVL | synth. | 1995.7 img/s | 3.29 Go | - |
| bf16 + CL | H100 NVL | synth. | 2671.9 img/s | 3.29 Go | - |
| bf16 + CL + compile | H100 NVL | synth. | **4350.3 img/s** | **3.07 Go** | - |
| meilleure config réelle benchmark | H100 NVL | small, 3 workers | **4243.3 img/s** | 3.07 Go | - |
| entraînement stabilisé | H100 NVL | small, 3 workers | 1407.8 img/s | - | **9.1 s** |
| DDP simple | 2 × L4 | synth. | 147.9 img/s | - | - |
| DDP + hook bf16 + accum. 8 | 2 × L4 | synth. | **750.2 img/s** | - | - |
| inférence fp32 compilée | CPU, 4 threads | val | 30.69 ms/image | 94.3 Mo poids | - |
| inférence int8 | CPU, 4 threads | val | **7.61 ms/image** | **23.9 Mo poids** | - |

L'évolution la plus nette sur un GPU vient de la combinaison :

```text
bf16 + channels_last + torch.compile
```

La meilleure mesure synthétique atteint 4350.3 img/s contre 737.0 img/s en fp32, soit environ **×5.9**.

Sur l'entraînement complet, la deuxième époque passe de 20.6 s pour la référence à 9.1 s, soit **×2.26**.

## 2. Pourquoi le DDP est loin de l'accélération idéale

Avec deux GPU identiques et sans surcoût, on pourrait espérer une accélération proche de ×2.

Ce n'est absolument pas ce que l'on observe avec le DDP simple :

```text
1 L4 : 465.1 img/s
2 L4 : 147.9 img/s
```

La cause principale apparaît directement dans le microbenchmark NCCL : l'all-reduce de 102 Mo prend **879.3 ms**, soit presque une seconde, alors qu'un pas de calcul sur un GPU ne prend que **137.6 ms**.

Le réseau Socket d'environ 1 Gbit/s domine donc largement le calcul.

Le chargement des données n'explique pas cette différence car les benchmarks DDP utilisent ici des données synthétiques. On isole justement le coût calcul + communication.

La synchronisation joue également un rôle : le processus le plus lent impose le rythme de tous les autres. Aucun GPU ne peut commencer arbitrairement le pas suivant pendant que l'autre termine sa communication.

Le `bf16-hook` améliore nettement le résultat en réduisant le volume échangé :

```text
147.9 → 276.3 img/s
```

Mais cela reste inférieur au mono-GPU.

Ce n'est qu'en augmentant fortement le rapport calcul/communication avec une accumulation de 8 micro-batchs que le deuxième GPU devient utile :

```text
490.3 img/s sur 1 L4
750.2 img/s sur 2 L4
```

On atteint alors un speedup de **1.53** et une efficacité d'environ **76.5 %**.

## 3. Configuration recommandée

### Entraînement

Pour entraîner ce ResNet-50 sur ce cluster, je choisirais en priorité **un H100** avec :

```text
bf16
channels_last
torch.compile
images small
pin_memory
plusieurs workers
```

Dans nos mesures, cette combinaison donne les meilleures performances tout en réduisant fortement la mémoire.

Je ne choisirais pas les deux L4 en DDP pour ce modèle si un H100 est disponible. Le réseau inter-nœuds est trop lent et le coût de communication annule une grande partie du gain du deuxième GPU. Même avec accumulation et compression des gradients, le débit de 750.2 img/s reste très inférieur aux performances obtenues sur le H100.

L'accumulation DDP devient intéressante seulement si les L4 sont les seules ressources disponibles ou si le calcul local par communication devient beaucoup plus important.

### Inférence CPU

Pour le déploiement CPU, je choisirais la variante **int8 compilée**.

Elle donne :

```text
taille       : 23.9 Mo
latence      : 7.61 ms/image avec 4 threads
top-1        : 99.4 %
accord fp32  : 100 %
```

Par rapport au fp32 compilé, le modèle est environ **3.95 fois plus petit** et **4.03 fois plus rapide**, sans perte de top-1 observée sur notre validation.

C'est donc le meilleur compromis mesuré entre taille, latence et précision.

---

## Conclusion

Ce TP montre que l'accélération d'un réseau ne dépend pas d'une seule optimisation.

Sur un GPU, le passage de fp32 à TF32 puis bf16 apporte déjà un gain important, mais `channels_last` et `torch.compile` permettent d'aller plus loin. À mesure que le GPU devient rapide, le chargement des données devient à son tour critique : le nombre de workers et le pré-redimensionnement des images ont alors une influence directe sur les performances.

Le DDP montre l'effet inverse : ajouter un GPU n'apporte pas automatiquement une accélération. Dans notre cas, le réseau d'environ 1 Gbit/s est beaucoup trop lent pour synchroniser efficacement les gradients du ResNet-50 à chaque pas. Il faut réduire le volume communiqué et augmenter la quantité de calcul entre deux communications pour obtenir un gain.

Enfin, pour l'inférence CPU, la quantification int8 est particulièrement efficace : le modèle final est presque quatre fois plus petit et quatre fois plus rapide que le fp32 compilé, sans perte de précision top-1 observée sur notre jeu de validation.