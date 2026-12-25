# GenAI Image Super-Resolution

Application Streamlit de super-résolution d’images avec Real-ESRGAN. Elle
permet d’agrandir une image en ×2 ou ×4, de comparer le résultat à l’original
et de télécharger l’image améliorée au format PNG. PSNR et SSIM sont calculés
si une image de référence haute résolution est fournie.

## Installation

Python 3.10 ou plus récent est recommandé. Installez PyTorch et torchvision
pour votre système depuis le [sélecteur officiel PyTorch](https://pytorch.org/get-started/locally/),
puis installez les dépendances :

```powershell
python -m pip install -r requirements.txt
```

## Lancement

```powershell
python -m streamlit run app.py
```

Au premier traitement, les poids pré-entraînés Real-ESRGAN nécessaires sont
téléchargés depuis les versions officielles du projet et placés dans
`~/.cache/genai-image-super-resolution`. Une connexion Internet est requise
pour ce premier téléchargement.

## Utilisation

1. Choisissez le facteur ×2 ou ×4.
2. Importez une image et cliquez sur **Améliorer l’image**.
3. Téléchargez le résultat ou importez une image de référence de mêmes
   dimensions pour obtenir les scores PSNR et SSIM.

La taille des tuiles peut être réduite pour limiter l’utilisation de mémoire
vidéo. Les métriques PSNR et SSIM nécessitent une référence haute résolution :
elles ne peuvent pas mesurer la qualité sans vérité terrain.

Le facteur ×2 est sélectionné par défaut pour les machines sans GPU. Le
traitement de grandes images sur CPU, en particulier en ×4, peut prendre
plusieurs minutes ; l’application affiche un indicateur pendant le calcul.
