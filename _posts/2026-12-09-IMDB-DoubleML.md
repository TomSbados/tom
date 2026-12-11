---
layout: post
title: Debiasing IMDB Reviews With Double ML
date: 2026-12-09
---

When I am looking for a new movie to watch, I find that the IMDB score most closely mimics the intrinsic "quality" of the movie. However, an issue arises when you are deciding between movies from different genres.


## The Problem
This issue is that a movie's score is biased by the genre it is in. An 8.0 for a pure "Comedy" is very different from a 8.0 for a "Drama." Cult classic comedies like *Ferris Bueller's Day Off* (7.8 Comedy), *Airplane* (7.7 Comedy), and *Monty Python's Life of Brian* (8.0 Comedy) sit in the top 5 of all Comedy movies, whereas an 8.0 isn't even enough to crack the top 20 in the pure Drama category.

Because of this, if you're in the mood for either genre, it can be hard to decide between *The Princess Bride* (8.0 Adventure,Comedy,Family) and *The Revenant* (8.0 Action,Drama,Western).


## Alternative Rating Methods
The naive solution would be to simply stack rank movies only against other movies from the same genre using their percentiles. That would place *Life of Brian* and *The Godfather* each at the 99th percentiles of their genres. However, while this might work for deciding between movies within the same genre, it ignores the reality that there are many more low-budget comedy movies with poor writing that a studio pushed through while the only drama movies that get through to production probably already had substantial backing. This will over-inflate comedy movies since it is competing against a much weaker pool.

Another option would be to fit a linear model on the concatenated movie features of `year, director, budget` with a multi-hot `genre` vector and observe the coefficients of each entry in `genre`. This beats the percentile score because it takes into account additional covariates but introduces regularization bias due to confounding of variables like `budget` and `genre`. When we fit a linear model with collinear features `budget, genre`, the model will either push one feature to zero (lasso) or split their coefficients (ridge) based on whichever feature had higher predictive power in our training data. This is great if we only care about *predictive* power, but it creates bias in our estimands.

## Confounder Bias
The question we have been asking is to isolate the effect of the genre on the rating to extract only the quality. However, there are many confounders that influence both the genre of the movie and the quality of the movie.

![Causal Graph](/assets/IMDB-DoubleML/Digraph.gv.jpg)

We can use double machine learning (DoubleML) to get an isolate the effect of genre $\rightarrow$ rating, giving us a metric we can use to compare *Life of Brian* and *The Godfather*.

## Double ML
Double ML is a method for applying expressive machine learning models to causal questions. From the causal diagram above, you can see that we have pretreatment confounder variables that effect both the observable "genre" and the unobserved "quality" of the film. We need to decouple how much of the final rating is attributable to the genre and remove that from the final rating to get a debiased score.

In double ML, we are modeling the interactions of three groups of variables:

- W: Pretreatment Confounders
- T: Treatment Variable (Genre)
- Y: Outcome (Rating)

We orthogonalize the treatment variable relative to the pretreatment confounders and we orthogonalize the outcome variable based on the pretreatment confounders.

### The Steps

1. Model $$g(W) \approx \mathbb{E}[Y \mid W]$$ and compute the residuals $$\tilde Y = Y - g(W)$$

    - This removes the information about the rating that came from the pretreatment confounders.
2. Model $$m(W) \approx \mathbb{E}[T \mid W]$$ and compute the residuals $$\tilde T = T - m(W)$$

    - This removes the information about the genre that came from the pretreatment confounders.
3. Regress $\tilde Y \sim \tilde T$.

    - Now that you have removed the variance explained by the common causes, you have the effect of $T$ on $Y$ that couldn't be "claimed" by $W$.

### Multi-hot Genre Features

An explicit call out we have to make for this particular dataset is that genres can co-occur which means we need to be careful of the final regression $\tilde Y \sim \tilde T$.

A multi-hot vector is the same as a one-hot vector but we have multiples 1s in a single row representing a "Dramedy" or "Romcom":

| Movie | Action | Adventure | Comedy | Drama | Horror |
| --- | --- | --- | --- | --- | --- |
| Indiana Jones | 1 | 1 | 0 | 0 | 0 |
| The Exorcist | 0 | 0 | 0 | 0 | 1 |
| The Princess Bride | 0 | 1 | 1 | 0 | 0 |

In our dataset, a movie can have up to 3 genres. The reason this needs careful handling is because we must run an unregularized regression in our final step, and when genres co-occur `(Action, Adventure)` this can inflate the standard errors in our final estimate.

![correlation](/assets/IMDB-DoubleML/Genre%20Correlation.jpg)

From the correlational heatmap, we can see that correlation between genres is fairly weak, with the notable exception of the (Action, Adventure, Animation) cluster. This is something we need to keep in mind, and may need to collapse genres into their own columns such as Action-Adventure and Adventure-Animation.

### Cross Fitting

Another important consideration is the handling of the error term, $\epsilon$. For our estimate to work, we need our models, $\{m, g\}$, to represent the actual information gained from $W$ rather than sample noise from overfitting.

We solve this by applying cross-fitting. We split our data into folds and only score data using models trained on the other folds. This solves overfitting because we are only scoring unseen data.

### Collider Bias

Finally, we need to address the causal graph - what data should we include in $W$?

One of the largest risks in this case is introducing collider bias. Given three variables $A,B,C$ if $A \to C$ and $B \to C$, including $C$ in our model can create a spurious correlation between $A$ and $B$, despite there being no arrows $A \leftrightarrow B$. You need hold back your desire to include variables like `budget, runtime, numVotes`. Even though their predictive power may be strong, they create spurious correlations because they have a common cause in `quality, genre`.

The easy way to avoid this is by only including variable that occur strictly before $T$ and $Y$ in the causal graph.

## Application to Movie Ratings

In this case, we use a set of pretreatment confounders shown in the causal graph above. Using `EconML` we can build a DoubleML object and fit to find the unbiased score.

### Pulling the Data

The data used comes from the daily [IMDB dataset](https://datasets.imdbws.com/) as well as an export from [TMDB](https://themoviedb.org).

<details markdown='1'>
<summary>IMDB Dataset Sample</summary>

|    | tconst    |   averageRating |   numVotes | primaryTitle     |   startYear |   runtimeMinutes | genres               |
|---:|:----------|----------------:|-----------:|:-----------------|------------:|-----------------:|:---------------------|
|  0 | tt0211443 |             4.5 |      68777 | Jason X          |        2001 |               92 | Action,Horror,Sci-Fi |
|  1 | tt0211465 |             6.1 |      26046 | Knockaround Guys |        2001 |               92 | Crime,Drama,Thriller |
|  2 | tt0211915 |             8.2 |     851066 | Amélie           |        2001 |              122 | Comedy,Romance       |

</details>

<details markdown='1'>
<summary>TMDB Dataset Sample</summary>

|    | imdb_id   | original_language   | has_poster   | tmdb_genres                    | keywords                                                             |   budget | is_sequel_or_franchise   | release_date   | mpaa_rating   | is_theatrical_release   | top_cast                                                              |   cast_count | writers                                                         |
|---:|:----------|:--------------------|:-------------|:-------------------------------|:---------------------------------------------------------------------|---------:|:-------------------------|:---------------|:--------------|:------------------------|:----------------------------------------------------------------------|-------------:|:----------------------------------------------------------------|
|  0 | tt0056575 | en                  | True         | ['Comedy' 'Romance']           | ['new york city' 'romcom' 'blonde' 'travel' 'falling in love'        |      nan | False                    | 1962-06-14     | NR            | True                    | [{'id': 2638, 'name': 'Cary Grant', 'popularity': 1.8876}             |           23 | [{'id': 73944, 'name': 'Nate Monaster', 'popularity': 0.3362}   |
</details>

### Fitting the Estimators

One of the major benefits of DML is the ability to use very expressive machine learning models like XGBoost.

```python
from econml.dml import LinearDML
from xgboost import XGBRegressor

est = LinearDML(
    model_y=XGBRegressor(),
    model_t=XGBRegressor(),
    discrete_outcome=False,
    cv=5,
)

est.fit(Y=Y, T=T, X=None, W=W, cache_values=True)
```

Once we confirm we have a good fit we can inspect our CATES with the following function:

```python
est.const_marginal_effect_interval()
```

Giving us the graph below:

<details markdown='1'>

<summary>Plot Code</summary>


```python

import matplotlib.pyplot as plt
import numpy as np

effects = est.const_marginal_effect().ravel()
names = np.array(genres.columns)

ci_low, ci_high = est.const_marginal_effect_interval(alpha=0.05)
ci_low, ci_high = ci_low.ravel(), ci_high.ravel()
has_ci = True

idx = np.argsort(effects)
effects = effects[idx]
names = names[idx]
if has_ci:
    ci_low, ci_high = ci_low[idx], ci_high[idx]
    xerr = np.vstack([effects - ci_low, ci_high - effects])

fig, ax = plt.subplots(figsize=(9, max(4, len(names) * 0.25)))

colors = ["#2b8cbe" if val >= 0 else "#e34a33" for val in effects]

ax.barh(
    names,
    effects,
    xerr=xerr if has_ci else None,
    color=colors,
    alpha=0.9,
    capsize=3,
    ecolor="#333333",
    error_kw={"elinewidth": 1.2}
)

ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.7)
ax.set_xlabel("Constant Marginal Treatment Effect (CATE)")
ax.set_title("Treatment Effect by Genre", fontsize=13, fontweight="bold", pad=12)
ax.grid(axis="x", linestyle=":", alpha=0.5)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig("assets/Effect Sizes.jpg")
plt.show()

```

</details>

![Genre Effects](/assets/IMDB-DoubleML/Effect%20Sizes.jpg)


As you can see, Documentary, Drama, and Animation benefit from substantial score boosts due to their genres, while Action, Family, and Horror face the opposite effect. This places a film like *The Exorcist* (8.1 Horror) with a +0.3 correction factor closer to an 8.6 Drama film with a -0.2 correction factor since it shatters its genre bias.

## The Unbiased Leaderboard

The largest changes come from movies that pushed well above their weight class. Notably, *Aliens* and *The Thing*, which fall under the categories that take the biggest hits (Action, Adventure, Horror) and (Horror, Mystery, Sci-Fi) respectively. Documentaries and dramas, which dominated the original top 10, had the largest drops in ranking.

<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; max-width: 1100px; margin: 20px auto; color: #111827;">
  <div style="display: flex; flex-wrap: wrap; gap: 16px; align-items: stretch;">
    <!-- LEFT: BASELINE TOP 10 -->
    <div style="flex: 1 1 460px; border: 1px solid #D1D5DB; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,0.05); background: #FFFFFF;">
      <div style="background-color: #374151; color: #FFFFFF; padding: 10px 14px; font-weight: 700; font-size: 14px;">
        Baseline Top 10 (Original IMDb)
      </div>
      <table style="width: 100%; border-collapse: collapse; font-size: 13px; text-align: left;">
        <thead>
          <tr style="background-color: #F3F4F6; color: #374151; border-bottom: 1px solid #D1D5DB;">
            <th style="padding: 8px 10px; width: 32px; text-align: center;">Rank</th>
            <th style="padding: 8px 10px;">Movie Title</th>
            <th style="padding: 8px 10px; text-align: center; width: 64px;">IMDb</th>
            <th style="padding: 8px 12px; text-align: center; width: 84px;">Change</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">1</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Shawshank Redemption</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.30</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.34</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">2</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Godfather</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.20</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.37</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">3</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Dark Knight</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.10</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #F3F4F6; color: #4B5563;">&rarr; 0.00</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">4</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Godfather Part II</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.00</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.37</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">5</td>
            <td style="padding: 8px 10px; font-weight: 600;">Schindler's List</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.00</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.60</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">6</td>
            <td style="padding: 8px 10px; font-weight: 600;">12 Angry Men</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.00</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.37</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">7</td>
            <td style="padding: 8px 10px; font-weight: 600;">LOTR: The Return of the King</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.00</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.12</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">8</td>
            <td style="padding: 8px 10px; font-weight: 600;">Attack on Titan: The Last Attack</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">8.90</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.24</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">9</td>
            <td style="padding: 8px 10px; font-weight: 600;">LOTR: The Fellowship of the Ring</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">8.90</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.12</span></td>
          </tr>
          <tr style="background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #6B7280; font-weight: 600;">10</td>
            <td style="padding: 8px 10px; font-weight: 600;">David Attenborough: A Life on Our Planet</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">8.90</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -1.01</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    <!-- RIGHT: DEBIASED TOP 10 -->
    <div style="flex: 1 1 460px; border: 1px solid #D1D5DB; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,0.05); background: #FFFFFF;">
      <div style="background-color: #374151; color: #FFFFFF; padding: 10px 14px; font-weight: 700; font-size: 14px;">
        Adjusted Top 10 (LinearDML)
      </div>
      <table style="width: 100%; border-collapse: collapse; font-size: 13px; text-align: left;">
        <thead>
          <tr style="background-color: #F3F4F6; color: #374151; border-bottom: 1px solid #D1D5DB;">
            <th style="padding: 8px 10px; width: 32px; text-align: center;">Rank</th>
            <th style="padding: 8px 10px;">Movie Title</th>
            <th style="padding: 8px 10px; text-align: center; width: 72px;">Debiased</th>
            <th style="padding: 8px 12px; text-align: center; width: 84px;">Change</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">1</td>
            <td style="padding: 8px 10px; font-weight: 600;">Aliens</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.22</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.82</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">2</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Dark Knight</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.10</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #F3F4F6; color: #4B5563;">&rarr; 0.00</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">3</td>
            <td style="padding: 8px 10px; font-weight: 600;">Inception</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.08</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.28</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">4</td>
            <td style="padding: 8px 10px; font-weight: 600;">Terminator 2: Judgment Day</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.07</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.47</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">5</td>
            <td style="padding: 8px 10px; font-weight: 600;">Star Wars: Ep. V - Empire Strikes Back</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.06</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.36</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">6</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Matrix</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.06</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.36</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">7</td>
            <td style="padding: 8px 10px; font-weight: 600;">Alien</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.04</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.64</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">8</td>
            <td style="padding: 8px 10px; font-weight: 600;">Star Wars: Ep. IV - A New Hope</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">9.03</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.43</span></td>
          </tr>
          <tr style="border-bottom: 1px solid #E5E7EB; background-color: #FFFFFF;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">9</td>
            <td style="padding: 8px 10px; font-weight: 600;">The Shawshank Redemption</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">8.96</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #FEE2E2; color: #B91C1C;">&#9660; -0.34</span></td>
          </tr>
          <tr style="background-color: #F9FAFB;">
            <td style="padding: 8px 10px; text-align: center; color: #111827; font-weight: 700;">10</td>
            <td style="padding: 8px 10px; font-weight: 600;">Interstellar</td>
            <td style="padding: 8px 10px; text-align: center; font-weight: 700;">8.95</td>
            <td style="padding: 8px 12px; text-align: center;"><span style="display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 11.5px; font-weight: 700; background-color: #DCFCE7; color: #15803D;">&#9650; +0.25</span></td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</div>
