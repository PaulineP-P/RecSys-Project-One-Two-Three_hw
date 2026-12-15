# FAR-Trans defence script

Team One Two Three. The nine slides take 7 minutes, including speaker handovers. Reserve the final 3 minutes for questions.

## 1. Can a better description improve the top ten?

**0:00–0:30 · Dinh Thi Hong Anh**

Imagine an investor who has bought one stock. Could a language model turn that single purchase into a better search query? We tested this by comparing a Qwen summary with a fixed template. We scored each top ten against all eligible assets the investor bought over the following month. Here is why we chose short histories.

## 2. Why study one to three purchases?

**0:30–1:15 · Polina Panasenkova**

Among 10,404 investors with purchase histories, the median was three buys. We took everyone up to that median. Three purchases of the same fund count as three. A person with ten buys falls outside this June study. We used the entire available history before June first.

We expected Qwen might emphasize distinctive details when evidence was scarce. We gave both methods the same names, counts and metadata. We used pretrained Qwen with no fine-tuning or news. It writes one paragraph. The ranking algorithm selects the assets.

## 3. From one purchase to ten recommendations

**1:15–2:00 · Polina Panasenkova**

One investor bought Aegean Airlines stock. The template lists those facts. We asked Qwen to summarize them in up to sixty words. Here is its actual response. The course Encoder rewrites descriptions of assets. We changed how the investor’s history was written.

TF-IDF gives rare catalog terms more weight. We compare each profile with all 767 asset descriptions by cosine similarity, sort the scores and keep the first ten. Both lists started with the stock and a corporate bond. The third recommendation changed.

## 4. Which comparison answers our question?

**2:00–2:50 · Polina Panasenkova**

Of the 5,943 investors, 150 bought an eligible asset in June. The others contributed zero. Our metric, nDCG at ten, rewards placing assets they bought near the top.

Latest Buy ranked highest. It places recent purchases first and fills remaining slots with popular assets. To isolate the effect of writing the profile, compare Qwen with the template. The same people, catalog and scoring rule give a difference of about 0.00015. The confidence interval includes zero, so we found no clear gain.

## 5. What did removing names change?

**2:50–3:40 · Polina Panasenkova**

We then asked a different question. Which facts should the profile keep? We removed asset names only from the facts given to Qwen. Its score fell by almost twenty-four percent. The asset catalog still contained the names.

One possible explanation is that the exact company or fund name helps TF-IDF match the profile to the right security. This test tells us that names helped in our setup. It leaves the mechanism open. We kept the named version for the official test. Anh will show what happened in a separate pilot.

## 6. An independent history-length check

**3:40–4:30 · Dinh Thi Hong Anh**

My pilot used a different Qwen model and a fixed group of 100 investors. Eleven bought an eligible asset. The full-history template scored 0.0296, followed by Qwen at 0.0110. Cutting the template to one purchase gave 0.0061. For these investors, keeping their earlier purchases helped.

I also counted a separate kind of error. The audit recorded three profiles out of a hundred that cited an asset identifier missing from the input. All hundred passed the format check. We cannot isolate how those three affected ranking. Valerii traced one purchase all the way down the ranked list.

## 7. The target at rank 25

**4:30–5:15 · Valerii Bobrov**

This investor had bought a balanced fund and a corporate bond. On June second they bought a money-market fund. With my fixed template, that fund was 171st in the catalog. A Qwen profile moved it to 25th.

That is a real change, but top-ten scoring gives it zero credit. Even a perfect tie-break would leave it at rank 24. I kept all the recommendations fixed when I extended the window from 30 to 90 days. The two methods tied on both windows, with 11 buyers in the first and 20 in the second.

## 8. The official test and the matched control

**5:15–6:20 · Valerii Bobrov**

The instructor selected 433 active investors. Each bought at least three different assets in the following sixty days. That condition concerns future purchases. Our rule counts past purchases. Only sixteen had short histories and received Qwen profiles. Both methods used Latest Buy for the other 417.

Before official scoring we fixed the version with names. The same rule with a template scored 0.502818. Qwen scored 0.502285. Latest Buy alone scored 0.501732. The difference between the first two rows isolates the rewrite. The much larger gap to the course Encoder also reflects our use of Latest Buy for most investors.

## 9. What can we conclude?

**6:20–7:00 · Valerii Bobrov**

For those sixteen investors, Qwen changed every ordered list. Fifteen scores stayed the same and one fell. This small group gives us limited evidence. We found no clear improvement from rewriting short histories with Qwen and this TF-IDF ranker. In June, preserving asset names helped. Those are the two findings we can defend. Thank you.

## 7:00–10:00 · Questions

Choose answers that address the panel’s questions.

### Why one to three purchases?

**Polina Panasenkova.** Three was the median across 10,404 June investors. Including the median gave us 150 buyers to evaluate instead of 113. We counted all eligible purchases before the cutoff, including repeats. We chose the threshold before the official test.

### Did you train a model or use news?

**Polina Panasenkova.** We used pretrained Qwen with a zero-shot prompt. Its inputs were past purchases and catalog fields known before the cutoff. TF-IDF estimates word frequencies from the eligible asset catalog. The pipeline uses no news feed, return forecasts or fine-tuning.

### Is this an Encoder or a Ranker?

**Polina Panasenkova.** The LLM is a user-side Encoder. It returns investor text. The fixed TF-IDF and cosine scorer returns asset IDs in rank order. The instructor's asset Encoder changes the catalog text. Its matched control uses original asset text.

### What exactly did the prompt say?

**Polina Panasenkova.** It begins “Write a factual English summary of this investor's past Buy transactions.” It asks for supplied facts only, every purchase count and at most 60 words. It disallows identifiers and inferred preferences. The saved Aegean example on slide 3 shows a real response.

### Why does Latest Buy also find new assets?

**Valerii Bobrov.** The course rule starts with distinct previously purchased assets in recency order. When that yields fewer than ten, it fills the remaining positions with assets popular before the cutoff. These can be first-time purchases for that investor.

### Why do the official scores look much larger than the June scores?

**Valerii Bobrov.** In June only 150 of 5,943 investors bought an eligible asset in the next 30 days, and all others contributed zero. The official 60-day cohort selects investors with at least three distinct future buys. Compare methods within each cohort. The two means answer different questions.

### Why keep Qwen when the official template scores higher?

**Valerii Bobrov.** We fixed the named Qwen method before the official evaluation. It led the two Qwen variants in June. We kept that decision and report the stronger official template beside it. Switching after seeing September scores would use the test for selection.

### Can you give another real ranking example?

**Dinh Thi Hong Anh.** In my 100-user pilot, one investor later bought Piraeus and Ellaktor. The latest-only template ranked Piraeus first, the full template ranked it third and Qwen ranked it fourth. All three top tens missed Ellaktor. That case shows how target position changes nDCG when hit counts agree.

### Did the unsupported IDs cause the lower score?

**Dinh Thi Hong Anh.** The June pilot recorded three affected users among one hundred valid profiles. The outputs were kept. The individual raw replies are unavailable for fresh inspection, and the audit did not isolate their effect on ranking.

### What did your team contribute?

**Dinh Thi Hong Anh.** We tested a user-side encoder against a same-input template, isolated the contribution of asset names and traced rank changes back to observed purchases. The course Encoder rewrites assets. Our experiment tests the investor text with a fixed catalog.

### What was the cost of the official model run?

**Valerii Bobrov.** We chose the named Qwen profile on the June development set. The final model was Qwen3-1.7B Q8_0, with 1.72 billion parameters. The CPU run took 74.65 seconds. Eight unique prompts covered 16 investors, with zero fallbacks.

### How can the rankings change but the scores stay tied?

**Valerii Bobrov.** Among 16 short histories the ordered lists changed for all 16 and membership changed for 14. nDCG rewards only relevant targets inside the top ten. The paired score was lower for one investor and equal for the other 15. The other 417 received identical rankings by design.

### Official run record

Commit 5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9. The files Team_Final/results/evaluator_team.json and evaluator_control.json give the exact scores. The matching prediction files are Team_Final/predictions.csv and Team_Final/results/matched_control.csv.
