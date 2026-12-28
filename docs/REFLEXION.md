# Comparaison des essais MLflow

| Essai | MAE test | RMSE test | R2 train | R2 test |
|---|---|---|---|---|
| regression-lineaire | 51,15 | 72,26 | 0,226 | 0,247 |
| random-forest | 44,14 | 63,10 | 0,513 | 0,425 |

**Modèle retenu :** Random Forest (max_depth=8, min_samples_leaf=50),
car ses erreurs sont plus faibles et son R2 plus élevé.

**Surapprentissage :** un premier essai dans le notebook (max_depth=12) donnait
R2 train 0,679 et R2 test 0,454. Le modèle retenu réduit l'écart entre train et
test, avec un R2 test un peu plus bas. Les réglages ont été choisis sur une
validation prise à la fin du train.