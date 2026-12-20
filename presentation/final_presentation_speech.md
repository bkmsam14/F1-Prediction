# Final presentation: speech for the 10-minute video

Slides: `presentation/F1_Final_Presentation.pptx` (17 slides; the same text is in each slide's speaker notes).

Text in *[brackets]* is what to do on screen, not what to say. Times assume a steady pace of about 135 words per minute, plus a few seconds for the demo clicks.

| # | Speaker | Part | Slides | Time | Words |
|---|---|---|---|---|---|
| 1 | Meriem Bahri | Project idea | slides 1–6 | 1:55 | 260 |
| 2 | Mourad Kouchkar | Pipeline and workflow | slides 7–9 | 1:55 | 264 |
| 3 | Rania Ben Moussa | Code overview (structure and models) | slides 10–11 | 1:35 | 212 |
| 4 | Mohamed Amine Zekri | Code overview (results and strategy simulator) | slides 12–13 | 2:05 | 284 |
| 5 | Mohamed Aymen ElHadhri | Dashboard demo and conclusion | slides 14–17 | 2:25 | 331 |
| | **Total** | | 17 slides | **10:00** | **1351** |

---

## 1. Meriem Bahri: Project idea (slides 1–6, about 1:55)

**Slide 1: Title**

Hello everyone. We are Meriem Bahri, Mourad Kouchkar, Rania Ben Moussa, Mohamed Amine Zekri and Mohamed Aymen ElHadhri. Our project is Predictive Race Strategy Optimization in Formula 1, a case study of Scuderia Ferrari.

**Slide 2: Outline**

In the next ten minutes, I will present the idea of the project. Mourad will explain our pipeline and workflow, Rania and Amine will walk you through the code, and Aymen will show our dashboard live and conclude.

**Slide 3: 1. Project Idea**

Let's start with the idea.

**Slide 4: Introduction**

In Formula 1, the result does not depend only on the driver. During the race, the team has to decide when to pit, which tyre compound to fit, and how long a set of tyres can last before it becomes too slow. So our question is: which pit-stop timing and tyre combination gives Ferrari the shortest race time?

**Slide 5: Project Overview**

To answer it, we predict the time of every lap with machine learning, and we compare eight models. The data is the official Formula 1 timing data from the FastF1 library: 131 races from 2020 to 2025. The models learn from 2020 to 2024 and are tested on 2025, a season they have never seen.

**Slide 6: What the project delivers**

Here is what we delivered. We compared eight models. Before the race, the best one, a Random Forest, is about 30 percent more accurate than a simple historical-average baseline. During the race, our live model, which also sees the laps already driven, is 63 percent more accurate. Our simulator then ranks every possible plan: 16,168 plans for the 2025 Italian Grand Prix. Mourad will now explain how we got there.

---

## 2. Mourad Kouchkar: Pipeline and workflow (slides 7–9, about 1:55)

**Slide 7: 2. Pipeline & Workflow**

Thank you Meriem. Our project follows a pipeline of eight steps, in two phases.

**Slide 8: The project pipeline**

The first row is the data phase, which we did for the midterm. Step one: we collected all 131 races with FastF1 and saved one CSV file per race. Step two: cleaning. We kept only dry, green-flag racing laps, so no pit laps, no Safety Car and no rain. That leaves 92,474 laps for training and 21,608 laps for the 2025 test. Step three: exploration and hypothesis tests. Step four: we built 25 features that are all known before the lap starts, so there is no leakage. Our target is lap delta: the lap time minus the median lap of the same race, so that short and long circuits become comparable. The second row is the final phase: we train eight models, tune and test them, use them in a strategy simulator, and show everything in a dashboard.

**Slide 9: Workflow: never train on the future**

The key rule of our workflow is: never train on the future. Laps of the same race look alike, so a random split would leak test races into training. That's why we split by season. To choose each model's settings, we train on 2020 to 2023 and validate on 2024. Then we retrain on 2020 to 2024 with the best settings and test only once on 2025, so the 2025 score is honest. As an extra check, we also trained on 2022 to 2024 only, after the new regulations. The models are ranked by MAE, the mean absolute error in seconds per lap. Rania will now show you how this is implemented.

---

## 3. Rania Ben Moussa: Code overview (structure and models) (slides 10–11, about 1:35)

**Slide 10: 3. Code Overview**

Thank you Mourad. Let's look at the code.

**Slide 11: How the code is organised**

On the left is the structure of the project. The midterm notebook prepares the data, and lap_time_models.ipynb does all the modelling and saves its outputs. The code that both the notebook and the dashboard need is in the src folder, so it is written only once. f1_models.py has two main functions. make_features turns readable columns, like tyre age, lap number, compound and team, into the 25 model features. build_models returns our eight models: the historical-average baseline, Ridge regression, K-nearest neighbours, Random Forest, XGBoost, LightGBM, CatBoost and NGBoost. Ridge, KNN and NGBoost get a StandardScaler inside a scikit-learn pipeline, so the scaling is learned only from the training data. The baseline is our own small scikit-learn estimator: it predicts the average lap delta of past laps with the same compound and tyre age. live.py adds nine features taken only from the laps already completed in the race, like the previous lap and the average on the current tyres, for the live model. Because all eight models follow the same scikit-learn interface, with fit and predict, one loop can tune, train and evaluate all of them. The notebook saves the trained models and result tables, and the dashboard only loads these files, so it opens instantly.

---

## 4. Mohamed Amine Zekri: Code overview (results and strategy simulator) (slides 12–13, about 2:05)

**Slide 12: Pre-race and live models, one fair test**

Thank you Rania. This is the main loop of the notebook. For each model, we take the best settings found on 2024, train on 2020 to 2024, predict 2025, and compute the error. The chart shows the pre-race leaderboard: the Random Forest wins with 0.690 seconds, and all models beat the baseline by 22 to 30 percent. The simplest settings won the tuning. Their biggest error is team pace changing between seasons. That is why we added live models: during the race, they also see the laps already driven, which shows the car's real pace that day. With the same test, the live Random Forest reaches 0.358 seconds, 62.8 percent better than the baseline, above our 50 percent goal. To be honest, simply copying the previous lap already gives 0.411 seconds, so the model adds 13 percent on top of that.

**Slide 13: From lap times to the best pit-stop plan**

Now, how do we turn lap times into a strategy? In strategy.py, lap_grid_predictions first predicts every lap, for every compound, tyre age and stint, for the chosen team. Then enumerate_strategies builds every one-stop and two-stop plan that uses at least two dry compounds, as the rules require. Each stint is limited to what teams really did: 30 laps on soft, 37 on medium and 45 on hard. The race time of a plan is the race median times the number of laps, plus the predicted lap deltas, plus the circuit's pit-stop loss for each stop. For example, at Monza 2025 we simulated 16,168 plans. The best is medium then soft, stopping on lap 23. Leclerc's real plan, medium for 33 laps then hard, is 10.2 seconds slower in the simulation, assuming a clean, dry race. Aymen will now show it in the dashboard.

---

## 5. Mohamed Aymen ElHadhri: Dashboard demo and conclusion (slides 14–17, about 2:25)

**Slide 14: 4. Dashboard Demo**

Thank you Amine. Now the live demo of our dashboard, the F1 Strategy Lab.

**Slide 15: The dashboard: F1 Strategy Lab**

We launch it by double-clicking run_dashboard.bat, and it opens in the browser. It has seven pages. *[Switch to the browser, open on the Overview page.]* The Overview page summarises the project and the key results. *[Click Model leaderboard.]* Here are the eight models ranked by their error on 2025, overall and on Ferrari's laps. *[Click Model explorer, choose Random Forest.]* We can study one model in detail: predicted against actual lap times, and where it makes errors, by tyre, team and Grand Prix. *[Click Lap-time predictor: Italian Grand Prix, Ferrari, MEDIUM, stint 2 starting on lap 20, tyre age 10.]* Here we choose a race, a team and a tyre situation, and every model predicts the lap time. *[Click Strategy simulator: Italian Grand Prix, Ferrari, Random Forest, up to 2 stops.]* This is the main page. The recommended plan is medium then soft, pitting on lap 23, and Leclerc's real plan is 10.2 seconds slower. Changing the race or the model recalculates everything. *[Click Live model.]* Finally, the live model. During a race, the team also knows every lap the driver has already completed, and this model uses those laps to predict the next one. The live Random Forest has an error of 0.358 seconds: 63 percent better than the baseline, above our 50 percent goal, and 13 percent better than simply repeating the last lap. *[Scroll down to Replay a 2025 race lap by lap: Italian Grand Prix, LEC.]* Here we replay Leclerc at Monza: the real lap times in black, the live prediction in red, and the pre-race prediction as a blue dotted line. The live error is 0.21 seconds, against 0.38 before the race.

**Slide 16: Conclusion**

*[Back to the slides.]* To conclude: before the race, all eight models beat the baseline by 22 to 30 percent. During the race, the live model predicts the next lap within 0.36 seconds, 63 percent better than the baseline. And the simulator turns these predictions into ranked pit-stop plans. Our main limits: no fuel data, no Safety Car or traffic, and only dry races. As future work, we would feed the live model into the simulator to update the strategy during the race, model Safety Cars and traffic, and add fuel and wet-race data.

**Slide 17: Thank you**

Thank you for watching. The report, the source code and this video are on Moodle.

---

## Recording tips

- Open the dashboard (`run_dashboard.bat`) **before** recording, and click through each page once so every page loads instantly during the demo.
- Record the slides in PowerPoint's slide show and the demo with screen sharing; Aymen switches from the slides to the browser on slide 15 and back for the conclusion.
- Each speaker ends with the handover sentence, so the cuts between people sound natural.
- Rehearse once with a timer: if the total is over 10 minutes, shorten the demo first (skip the Model explorer).
