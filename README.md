# Predicting and Segmenting Steam Games

What makes a Steam game well reviewed, popular, and part of a natural segment?

Final project for DSP310 at the University of Rhode Island, December 2026, by Colton Martin.

## Overview

One dataset of about 154,000 Steam games, three tasks:

| Task | Question | Target |
|---|---|---|
| Classification | Is a game well reviewed? | 80% or more positive reviews |
| Regression | How many players does it attract? | Log of peak concurrent users |
| Clustering | What natural segments exist, and do they match official genres? | None (unsupervised) |

## Key results

- **Reviews:** gradient boosting did best, with a test AUC of 0.764.
- **Players:** gradient boosting reached a test R² of 0.412, against 0.254 for linear regression.
- **Segments:** six K-means clusters overlap only weakly with official genres (NMI 0.095). Adding the cluster label as a feature did not meaningfully change either model.
- **Strongest signals for reviews:** release year, then price, then number of platforms and achievements.

### Classification (test set)

| Model | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Logistic regression | 0.658 | 0.677 | 0.731 | 0.715 |
| Decision tree | 0.650 | 0.649 | 0.799 | 0.699 |
| Random forest | 0.689 | 0.693 | 0.786 | 0.754 |
| Gradient boosting | 0.700 | 0.711 | 0.770 | 0.763 |
| Gradient boosting, class weighted | 0.696 | 0.737 | 0.700 | **0.764** |

Class-weighted versions of the other models are in the notebook. About 55% of games in this set are well reviewed.

![Confusion matrix, ROC curves, and permutation importance](figures/classification_results.png)

### Regression (test set)

| Model | R² |
|---|---|
| Linear | 0.254 |
| Ridge | 0.254 |
| Lasso | 0.251 |
| Gradient boosting | **0.412** |

![Predicted vs actual values and residuals](figures/regression_results.png)

### Segments

| Cluster | What defines it |
|---|---|
| 0 | Shooter and horror: First-Person, Horror, Multiplayer |
| 1 | Few tags, recent releases, mixed genres |
| 2 | Mature RPG: RPG, Violent, Pixel Graphics |
| 3 | Casual and relaxing: Puzzle, Relaxing, Arcade |
| 4 | Non-game software: Utilities, Audio and Photo Editing |
| 5 | Few tags, recent releases, mostly outside the top genres |

![Clusters compared with official genres](figures/cluster_vs_genre.png)

## Method

1. **Clean:** drop duplicates, unparseable release dates, and prices outside $0 to $200, leaving 154,212 games.
2. **Filter:** use games with 50 or more reviews for classification (30,561) and games with at least one peak player for regression (19,722).
3. **Features:** price, release year and month, required age, DLC count, achievements, languages, platforms, genres, and the top 30 tags.
4. **Evaluate:** 80/20 split with a fixed seed, and 5-fold cross-validation on the training data.

## Limitations

- The filters exclude most games on Steam, so the prediction results describe games that already have some attention.
- Tags, DLC, achievements, and price are a snapshot from the dataset and can change after launch.
- Results show association, not cause.

## Repository contents

| Path | Contents |
|---|---|
| [`DSP310Final.ipynb`](DSP310Final.ipynb) | Full analysis with saved outputs |
| [`slides/`](slides/DSP310_Final_Presentation.pdf) | Final presentation (PDF) |
| `figures/` | Charts exported from the notebook |

## Running it

```
pip install -r requirements.txt
jupyter notebook DSP310Final.ipynb
```

The notebook downloads the data with `kagglehub`, so the dataset is not stored here. The dataset may be updated over time, so a rerun can give slightly different numbers.

## Data

[Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) by Fronkon Games, on Kaggle.
