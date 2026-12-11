# 🩺 Augmentation de données dermatologiques par modèle de diffusion

> **Aider l'IA à détecter les maladies de peau rares** en générant des images synthétiques avec un modèle de diffusion conditionnel (HAM10000).
> *Mini-projet d'intelligence artificielle — démonstration de recherche, **pas d'usage clinique**.*

<!-- Optionnel : remplacer par le lien réel du notebook
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<utilisateur>/<depot>/blob/main/notebook/PROJJAIIAIAI.ipynb)
-->

## Sommaire

1. [Le problème](#le-problème)
2. [L'idée](#lidée)
3. [Résultats](#résultats)
4. [Structure du dépôt](#structure-du-dépôt)
5. [Données](#données)
6. [Installation et exécution](#installation-et-exécution)
7. [Ordre d'exécution du notebook](#ordre-dexécution-du-notebook)
8. [Interface de démonstration](#interface-de-démonstration)
9. [Reproductibilité](#reproductibilité)
10. [Limites et perspectives](#limites-et-perspectives)
11. [Références](#références)
12. [Auteurs et licence](#auteurs-et-licence)

## Le problème

Les systèmes d'aide au diagnostic dermatologique apprennent sur des images annotées par biopsie, coûteuses à obtenir. Or les données sont très déséquilibrées : dans **HAM10000** (10 015 images, 7 diagnostics), 67 % des images sont des grains de beauté bénins (nævus), contre **1,1 % de dermatofibromes** et 1,4 % de lésions vasculaires.

Un classifieur entraîné tel quel obtient une bonne précision globale en ignorant les cas rares. Notre premier essai (détection binaire du mélanome) affichait **88,7 % de précision pour 0,3 % de rappel** : la précision globale est trompeuse.

**Question de recherche :** des images synthétiques des maladies rares améliorent-elles leur détection, et fait-on mieux que les techniques classiques de rééquilibrage ?

## L'idée

Un **modèle de diffusion conditionnel** (U-Net à attention, guidance sans classifieur), entraîné sur **toutes les classes** du jeu d'entraînement, génère des images des maladies rares. Les cas rares profitent ainsi de ce que le modèle apprend des classes abondantes (textures de peau, poils, éclairage). Les images sont filtrées (retrait des quasi-copies et des images aberrantes), puis utilisées pour entraîner un classifieur **EfficientNet-B0**.

```
HAM10000 → découpage par lésion → diffusion conditionnelle (train seul) → génération → filtre
                    │                                                                     │
                    └──── vraies images d'entraînement ──────────────┐                    │
                                                                     ▼                    ▼
                                                              EfficientNet-B0  ◄── images synthétiques
                                                                     │
                                                                     ▼
                                                        évaluation sur un test 100 % réel → interface
```

Deux façons d'utiliser les images générées sont comparées :

| Recette | Principe |
|---|---|
| **A : mélange simple** | Vraies images + images générées, un seul entraînement |
| **B : affinage** | Pré-entraînement mixte (8 epochs), puis affinage sur le réel seul avec pondération (4 epochs) |

### Protocole (sans fuite de données)

- **Découpage par lésion** (≈ 70 / 10 / 20 %, `GroupShuffleSplit`) : une même lésion n'apparaît jamais à la fois dans l'entraînement et dans le test.
- Le **générateur ne voit que l'ensemble d'entraînement** ; le **test est 100 % réel** ; la validation sert à choisir le meilleur état du classifieur, jamais le test.
- Références : entraînement brut, pondération des classes, copie des cas rares + rotations. Pour la recette B : deux **contrôles appariés** sans images générées.
- **5 répétitions** par scénario (graines 0 à 4), moyenne ± écart-type, tests de Welch.

## Résultats

Test 100 % réel, moyenne ± écart-type sur 5 répétitions (en %).

| Approche | Préc. équilibrée | Score F1 | Cas rares détectés | Mélanomes détectés | Nævus reconnus |
|---|---|---|---|---|---|
| Entraînement brut | 63,2 ± 1,9 | 66,4 ± 2,1 | 58,5 ± 3,2 | 53,7 ± 1,0 | 95,7 ± 0,5 |
| Pondération des classes | 67,8 ± 1,9 | 65,1 ± 1,9 | 65,7 ± 2,4 | 57,6 ± 3,6 | 91,4 ± 0,9 |
| Copie des cas rares + rotations | 66,4 ± 1,6 | 65,7 ± 1,8 | 63,7 ± 1,5 | 58,1 ± 6,1 | 92,5 ± 3,0 |
| **Diffusion + filtre (recette A)** | 69,6 ± 2,1 | **70,6 ± 1,3** | 68,9 ± 3,4 | 52,0 ± 4,1 | 95,4 ± 1,0 |
| **Diffusion + affinage (recette B)** | **72,1 ± 1,1** | 63,2 ± 1,1 | **73,7 ± 2,0** | 55,0 ± 1,9 | 87,5 ± 0,9 |

**À retenir**

- **Recette A :** +10,4 pts de cas rares détectés face à l'entraînement brut (p = 0,001) et +5,5 pts de score F1 face à la pondération (p < 0,001). Sur la précision équilibrée face à la pondération, l'écart (+1,8 pt) n'est pas significatif (p = 0,19).
- **Recette B :** +5,4 et +4,0 pts de précision équilibrée, +9,7 et +6,6 pts de cas rares face à deux contrôles appariés sans images générées (p ≤ 0,002) : le gain vient bien des images générées. Contrepartie : davantage de fausses alertes (nævus reconnus à 87,5 %), donc un score F1 inchangé.
- **Mélanome :** pas d'amélioration (AUC ≈ 0,90 pour toutes les approches).
- **Variantes de correction des couleurs** (v1, v2) : n'améliorent pas la classification (ablation négative documentée).

<!-- Ajouter vos captures dans docs/figures/ puis décommenter :
![Résultats](docs/figures/resultats.png)
![Détail par maladie](docs/figures/detail_par_maladie.png)
![Interface – génération](docs/figures/interface_generation.png)
-->

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebook/
│   └── PROJJAIIAIAI.ipynb        # notebook complet (sorties effacées avant le commit)
└── docs/
    ├── rapport.pdf               # rapport du projet
    ├── soutenance.pdf            # diapositives
    └── figures/                  # captures d'écran (interface, résultats)
```

> Les données, les poids des modèles (`*.pt`), les jeux synthétiques (`*.npz`) et les fichiers de résultats ne sont **pas versionnés** (taille). Le notebook les régénère et les enregistre sur Google Drive.

## Données

**HAM10000** (Tschandl et al., 2018), téléchargé depuis Kaggle : [`kmader/skin-cancer-mnist-ham10000`](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).

| Code | Diagnostic | Images |
|---|---|---|
| nv | Nævus mélanocytaire | 6 705 |
| mel | Mélanome | 1 113 |
| bkl | Kératose bénigne | 1 099 |
| bcc | Carcinome basocellulaire | 514 |
| akiec | Kératose actinique | 327 |
| vasc | Lésion vasculaire | 142 |
| df | Dermatofibrome | 115 |

Les images sont redimensionnées en **64×64** pour le générateur (coût de calcul). Le classifieur les agrandit en 128×128. Consultez la licence du jeu de données avant toute réutilisation.

## Installation et exécution

Le projet a été développé sur **Google Colab (GPU T4)**. Un GPU est nécessaire pour l'entraînement et la génération.

```bash
pip install -r requirements.txt
```

Dans Colab, la première cellule du notebook installe les dépendances :

```python
!pip -q install diffusers accelerate gradio kaggle
!pip -q install torchmetrics torch-fidelity
```

1. Ouvrir `notebook/PROJJAIIAIAI.ipynb` dans Google Colab et activer un **GPU** (*Exécution → Modifier le type d'exécution*).
2. Créer un jeton API Kaggle (*Settings → API → Create New Token*) et l'importer quand le notebook le demande.
   **⚠️ Ne jamais committer `kaggle.json` ni laisser son contenu dans les sorties du notebook.**
3. Monter Google Drive (les chemins du notebook commencent par `/content/drive/MyDrive/`) et adapter ces chemins à votre arborescence si besoin.
4. Exécuter les cellules dans l'ordre ci-dessous.

## Ordre d'exécution du notebook

| Étape | Contenu | Fichiers produits (Drive) |
|---|---|---|
| 1. Données | Téléchargement HAM10000, redimensionnement 64×64, étiquettes 7 classes, groupes par lésion | `ham64_7cls.npz` |
| 2. Découpage | Train / validation / test groupés par lésion | — |
| 3. Classifieur et baseline | EfficientNet-B0, fonctions d'entraînement et d'évaluation | `base_model.pt` |
| 4. Générateur | Diffusion conditionnelle (200 epochs, EMA, guidance sans classifieur), échantillonnage DDIM | `ema.pt` |
| 5. Génération et filtre | Images synthétiques, filtre par distance au plus proche voisin | `synth.npz`, `filter_stats.pkl` |
| 6. Évaluation du générateur | Distances aux voisins réels, KID par classe, ablation du nombre d'images | `nn_distances.png`, `kid.csv`, `ablation_target.csv` |
| 7. Expériences | 5 scénarios × 5 répétitions (brut, pondération, copie, diffusion avec/sans filtre) | `results_raw.csv`, `conf.pkl`, `models/*.pt` |
| 8. Variantes | Corrections de couleur v1 et v2 (cellules « C V1 » et suivantes) | lignes ajoutées à `results_raw.csv` |
| 9. Recette B et contrôles | Cellules **E6** et **E6b** | lignes ajoutées à `results_raw.csv` |
| 10. Interface | Cellule Gradio (5 onglets) | — |

**Cellules utilitaires**

- **`KIT DE SURVIE`** puis **`#cellule 30`** : à exécuter à chaque ouverture de Colab (ou après une déconnexion) pour recharger données, modèles, générateur et extracteur de caractéristiques avant l'interface.
- **`E1`** : diagnostic de l'échantillonneur (DDPM 1000 pas contre DDIM 50 pas) et outil de contrôle des couleurs.
- **`E2` à `E5`** : piste expérimentale (générateur v2 en *v-prediction*) fournie mais **non utilisée** pour les résultats rapportés.

## Interface de démonstration

Une interface **Gradio** (lien public temporaire avec `share=True`) rend les résultats lisibles pour un public non spécialiste :

| Onglet | Contenu |
|---|---|
| Comprendre le projet | Problème, idée, glossaire |
| Génération | Fabrication d'images d'une maladie et comparaison avec la vraie image la plus proche |
| Diagnostic comparatif | Cas réels où le modèle de référence et le modèle augmenté diffèrent |
| Résultats | Tableaux, graphiques et conclusions en clair, calculés à partir de `results_raw.csv` |
| Qualité et limites | Distances, KID, diagnostic des couleurs |

Pour la lancer : exécuter le `KIT DE SURVIE`, la `#cellule 30`, puis la cellule de l'interface (nécessite `results_raw.csv`, `filter_stats.pkl` et les modèles `models/base_s0.pt` et `models/diff_fil_s0.pt`).

## Reproductibilité

- Graines des classifieurs : 0 à 4. Découpage : `random_state=0`.
- Les images synthétiques sont générées une seule fois ; la variabilité mesurée porte donc sur l'entraînement du classifieur, pas sur le générateur.
- Les comparaisons utilisent des tests de Welch sur 5 répétitions et plusieurs comparaisons non corrigées : les p-values entre 0,01 et 0,05 sont à lire comme indicatives.

## Limites et perspectives

- Le **mélanome** n'est pas mieux détecté.
- Images en **64×64** et couleurs parfois irréalistes : le diagnostic montre que le défaut vient du modèle et non de la vitesse d'échantillonnage.
- Un seul jeu de données, aucune validation clinique.

**Pistes :** réentraîner le générateur en *v-prediction* et à plus haute résolution (diffusion latente), cibler le mélanome (génération contrôlée, filtre fondé sur un classifieur), valider sur ISIC et avec des dermatologues, étudier les garanties de confidentialité des données synthétiques.

## Références

- Tschandl P. et al. *The HAM10000 dataset…* Scientific Data, 2018.
- Ho J. et al. *Denoising Diffusion Probabilistic Models.* NeurIPS, 2020.
- Song J. et al. *Denoising Diffusion Implicit Models.* ICLR, 2021.
- Ho J., Salimans T. *Classifier-Free Diffusion Guidance.* 2021.
- Dhariwal P., Nichol A. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS, 2021.
- Tan M., Le Q. *EfficientNet.* ICML, 2019.
- Frid-Adar M. et al. *GAN-based synthetic medical image augmentation…* Neurocomputing, 2018.
- Müller-Franzes G. et al. *Diffusion Probabilistic Models beat GANs on Medical Images.* arXiv:2212.07501, 2022.

La liste complète figure dans le rapport (`docs/rapport.pdf`).

## Auteurs et licence

- **Auteurs :** [Prénom NOM] · [Prénom NOM] — Encadrant(e) : [Nom] — [Établissement], [2026-2027]
- **Licence du code :** [à choisir, par exemple MIT]. Les données HAM10000 restent soumises à leur propre licence.

> ⚠️ Ce projet est une démonstration de recherche. Il ne doit pas être utilisé pour un diagnostic médical.
