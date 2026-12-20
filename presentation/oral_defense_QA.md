# Oral defense — likely questions and answers

All numbers come from `data_science_midterm.ipynb` (saved in `data/processed/key_results.json`).

## Dataset

**1. Where does the data come from, and how big is it?**
From FastF1 (version 3.9.0), an open-source Python package that reads the official Formula 1 timing data. We downloaded the main race of every Grand Prix from 2020 to 2025: 131 races, 143,396 rows and 23 columns. Each row is one lap by one driver in one race.

**2. Why is 2025 kept aside?**
`F1.pdf` reserves 2025 as the test season for the future model. If we explored it, or fitted anything on it (cleaning thresholds, scaler), our decisions would be influenced by the data we later test on, and the evaluation would be too optimistic. 2025 is cleaned with exactly the same recipe, but we only look at counts.

**3. Did you need an account?**
Yes. Since October 2026, Formula 1 requires an F1 TV Access login to download timing data, and FastF1 3.9 supports this. Every race was saved once as a CSV in `data/raw/`, so the notebook runs without logging in.

**4. What is `lap_delta`, and why not just use the lap time?**
`lap_delta` = lap time − the median clean lap time of the same race. A lap at Monza (about 80 s) and at Spa (about 105 s) can't be compared in raw seconds. `F1.pdf` suggests measuring each lap against a typical clean lap of that race. The raw `LapTimeSec` is still kept in the saved files.

## Preprocessing

**5. Which laps did you remove, and why?**
Laps that don't show normal dry racing pace: missing lap time (613), lap 1 (2,082), pit in- or out-laps (7,220), Safety Car / VSC / red flag / unknown status (6,097), rain or wet tyres (7,163), missing or UNKNOWN tyre information (506), and outliers outside ±7 % of the race median (552). That leaves 92,474 of 116,707 training laps (79.2 %).

**6. Why remove missing values instead of imputing them?**
Fewer than 0.6 % of laps are affected. Imputing a lap time would invent the target. Imputing a compound or tyre age would invent the very variables we study.

**7. Why ±7 % for outliers and not the IQR rule from the labs?**
The Tukey fences [0.960, 1.040] are symmetric and tight. They would remove 2,026 laps, including genuine fast laps late in a race (low fuel). The lap-time distribution has a long right tail and a short left one. ±7 % (similar to F1's 107 % rule) removes only 552 clear anomalies (0.59 %).

**8. How did you handle inconsistent categories?**
The 15 team names were merged into 10 teams (sponsor changes: Renault → Alpine, Racing Point → Aston Martin, AlphaTauri / RB → RB, Alfa Romeo / Kick Sauber → Sauber). Wet compounds and UNKNOWN labels were removed. Track status codes are combined strings (for example "124"), so we search the string for the codes 4, 5, 6 or 7.

**9. How do you prevent data leakage?**
(1) No feature uses information from after the lap starts, so `Position` is excluded. (2) The scaler is fitted on 2020–2024 only and then applied to 2025. (3) The cleaning recipe learns nothing global: every reference is computed inside each race.

## EDA and statistics

**10. Your first degradation plot shows older tyres getting faster. Is that wrong?**
The plot is correct, but it's confounded. Over a race the car burns fuel and gets about 2 s faster (from +1.3 s to −0.9 s). Tyre age increases with race progress (r = 0.49), and fast cars run longer stints. So that plot mixes tyres, fuel and cars. This is why we compared laps within the same stint.

**11. What did the within-stint analysis show?**
The first flying lap on new tyres is slower (warm-up: +0.26 s SOFT, +0.22 s MEDIUM, +0.08 s HARD). After that, MEDIUM and HARD lap times stay roughly flat: tyre wear is cancelled by fuel burn (net −0.008 s per lap). SOFT stints get slower (net +0.009 s per lap).

**12. Why ANOVA for Test 1? What are its assumptions?**
We compare the means of three independent groups (SOFT, MEDIUM, HARD stints). Running three t-tests would raise the false-positive risk. Its assumptions are independent observations (we use one slope per stint, not one value per lap), roughly normal groups (the groups are large, so their means are close to normal) and equal variances. Levene's test rejected equal variances, so we confirmed with Kruskal–Wallis, which needs neither normality nor equal variances.

**13. What did Test 1 find?**
F = 11.26, p ≈ 1.3 × 10⁻⁵, so we reject H₀. Kruskal–Wallis agrees (p ≈ 3.5 × 10⁻⁵). Tukey shows that SOFT loses about 0.017 s per lap more than MEDIUM and HARD (p < 0.001), and that MEDIUM and HARD don't differ (p = 0.99).

**14. Is that difference important?**
Statistically yes, in size it's small: η² = 0.005, so the compound explains about 0.5 % of the stint-to-stint variation. It still matters in practice because it accumulates: after 20 laps a soft-tyre lap has lost about 0.33 s more. That is why softs are used for short stints.

**15. Why Welch's t-test for Ferrari?**
There are two independent groups, and Levene's test showed unequal variances (p ≈ 2 × 10⁻⁴⁰). Welch's test doesn't assume equal variances. Result: t(12,098) = −45.1, p < 0.001. Ferrari was 0.59 s per lap faster than the field average (95 % CI 0.57–0.62 s), with Cohen's d = 0.45 (small to medium).

**16. So Ferrari was the fastest team?**
No. The comparison is against the whole field, including the slowest teams. Red Bull and Mercedes had faster medians. The gap also varies by season (Ferrari was slower in 2020). And laps from the same driver are not independent, so the p-value is optimistic. The test shows a difference, not its cause.

**17. Your normality tests rejected normality. Why use t-tests and ANOVA anyway?**
With about 92,000 laps these tests detect even tiny departures. The distribution is close to a bell shape (skewness 0.37). The groups are very large, so their means are approximately normal (central limit theorem). We also confirmed Test 1 with a rank-based test.

**18. What does the correlation analysis say?**
The strongest relationship with `lap_delta` is race progress (Pearson −0.55, Spearman −0.58): laps get faster as fuel burns. Tyre age is only weakly correlated (−0.14) because its effect is hidden. LapNumber and RaceProgress are almost the same variable (0.96). Correlation is not causation.

## Feature engineering

**19. Which features did you create and why?**
- `RaceProgress` (lap / total laps): stands in for fuel burn and makes races comparable.
- `WarmUpLap`: first flying lap after a stop, about 0.34 s slower.
- `PostRegs2022`: the 2022 car and tyre regulation change.
- Tyre age × compound interactions: let each compound have its own degradation slope.

We also one-hot encoded compound and team.

**20. Why did you drop some features?**
They were near-duplicates. StintLap correlates 0.984 with TyreLife, and LapNumber and LapsRemaining correlate about 0.96 with RaceProgress. We kept the more meaningful one in each pair. `Position` was excluded because it would leak.

**21. Why no log transform and no PCA?**
The models planned in `F1.pdf` (Random Forest, XGBoost) are tree-based and aren't affected by monotonic transforms, and tyre age in laps is easier to interpret. PCA needed 7 of 9 components to reach 90 % of the variance, so it compresses very little and would make the features hard to explain.

**22. Did you train a model?**
No. The midterm rubric stops at feature engineering. The next steps are the baseline, Random Forest and XGBoost from `F1.pdf`, evaluated on 2025 with MAE and RMSE.

## Limitations

**23. What are the main limitations?**
- There is no fuel data, so we can only measure the net effect of tyre wear and fuel burn.
- Laps aren't independent, so p-values are optimistic.
- Compound names are relative: SOFT is a different Pirelli compound (C1–C5) at each race.
- Only dry, green-flag laps are covered.
- The race-median reference uses the whole race.
- Strategies changed across seasons, and 2025 shows fewer stints.
