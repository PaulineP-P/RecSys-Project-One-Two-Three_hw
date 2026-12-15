# FAR-Trans defence script

Team One Two Three. The ten slides take 7 minutes, including speaker handovers. Reserve the final 3 minutes for questions.

## 1. Can a better description improve the top ten?

**0:00–0:28 · Dinh Thi Hong Anh**

Imagine an investor who has bought just one stock. Could Qwen turn that purchase into a better search query than a simple template? We tested this by ranking ten assets and checking which ones the investor later bought. We focused on investors with very little purchase history.

## 2. Why only 16 of 433?

**0:28–1:25 · Dinh Thi Hong Anh**

In June, we started with 10,404 investors who had bought at least one asset. The median was three purchases. We included everyone up to that median, counting repeat buys across their entire history. That gave us 5,943 people, or 57 percent.

We fixed this rule before the official test. The September benchmark selected active investors. Each had bought something in June through August and bought at least three different assets in the next sixty days. Only sixteen had short histories before September. We still ranked assets for all 433. Future purchases determined eligibility and scoring. Our model saw only past data.

## 3. Who chooses the ten assets?

**1:25–2:00 · Dinh Thi Hong Anh**

We thought Qwen might highlight useful details in a short history. Both methods get the same purchase counts, names and catalog fields. The template lists those facts. Pretrained Qwen writes up to sixty words using only those facts, without fine-tuning or news. The same algorithm ranks the assets for both profiles. Polina will show you an example.

## 4. One purchase of Aegean Airlines stock

**2:00–2:37 · Polina Panasenkova**

Here is an actual response for an investor who bought Aegean Airlines stock once. Qwen describes the investor’s history. The course Encoder rewrites asset descriptions.

TF-IDF gives rare catalog terms more weight. We compare the profile with all 767 June assets using cosine similarity, sort and take the top ten. Both lists started with the stock and a corporate bond. The third recommendation changed.

## 5. What does the June comparison tell us?

**2:37–3:17 · Polina Panasenkova**

Only 150 of the 5,943 investors bought an eligible asset in June. The rest scored zero. Our metric rewards ranking actual purchases near the top. Latest Buy performed best overall. It puts past purchases first and fills open positions by popularity.

To isolate the rewrite, compare Qwen with the template. The difference was about 0.00015. The confidence interval includes zero, so we found no clear gain.

## 6. Why did we keep asset names?

**3:17–3:50 · Polina Panasenkova**

We removed names only from the facts given to Qwen. The catalog still contained them. The score fell by almost twenty-four percent. An exact name may help the profile match the same security in the catalog. We kept the named version for the official test because it performed better in June. Anh, what happened when you shortened the history?

## 7. What happens when the history is shorter?

**3:50–4:28 · Dinh Thi Hong Anh**

In my pilot, I compared full and shortened histories for 100 investors using templates and Qwen 2.5. Eleven bought an eligible asset in June. The full-history template scored highest, followed by Qwen and then the latest-only template.

Three generated profiles cited an asset identifier missing from the input. All passed the format check. We cannot tell how those errors affected ranking. Valerii will show how a ranking can change without improving the score.

## 8. A purchase outside the top ten

**4:28–5:05 · Valerii Bobrov**

This investor bought a balanced fund and a corporate bond. Later they bought a money-market fund. It ranked 171st with the template and 25th with Qwen. Twenty-three assets scored strictly higher. Even the best tie-break could only move it to 24th. Both methods missed that purchase. Extending the evaluation from thirty to ninety days also left the two pilot methods tied.

## 9. What does the official score measure?

**5:05–6:16 · Valerii Bobrov**

The official evaluator checked ten distinct assets for each of the 433 investors and averaged their nDCG scores. Our team method scored 0.502285. It uses Qwen for the sixteen short histories and Latest Buy for the other 417. The matched template scored 0.502818. Those two rows differ only in how we write the short profiles.

Because 417 lists are identical, the overall gap is small by design. We kept the method chosen before the official test. The comparison with Latest Buy alone measures a different change, since it also changes the ranking algorithm for the sixteen.

## 10. What can we conclude about the 16?

**6:16–7:00 · Valerii Bobrov**

Among the sixteen investors, Qwen changed all sixteen ordered lists. Fifteen scores stayed the same and one fell. The mean was 0.2494 with Qwen and 0.2639 with the template. One investor accounts for the entire gap. We found no clear benefit from rewriting these short histories under TF-IDF. Sixteen cases give us limited evidence about other investors. Thank you.

## 7:00–10:00 · Questions

Choose answers that address the panel’s questions.

### Why one to three purchases?

**Dinh Thi Hong Anh.** Three was the median. Including investors at the median gave us 150 June buyers instead of 113. That was a development decision. We counted all earlier buys, including repeats. An investor with ten purchases belongs to the longer-history group.

### Did you train a model or use news?

**Dinh Thi Hong Anh.** We used pretrained Qwen with a zero-shot prompt. Its inputs were past purchases and catalog fields known before the cutoff. TF-IDF estimates word frequencies from the eligible asset catalog. The pipeline uses no news feed, return forecasts or fine-tuning.

### Is this an Encoder or a Ranker?

**Dinh Thi Hong Anh.** The LLM is a user-side Encoder. It returns investor text. The fixed TF-IDF and cosine scorer returns asset IDs in rank order. The instructor's asset Encoder changes the catalog text. Its matched control uses original asset text.

### What exactly did the prompt say?

**Polina Panasenkova.** It begins “Write a factual English summary of this investor's past Buy transactions.” It asks for supplied facts only, every purchase count and at most 60 words. It disallows identifiers and inferred preferences. The saved Aegean example on slide 4 shows a real response.

### Did you use future purchases to predict the past?

**Valerii Bobrov.** The course supplied the list of 433 investors. Our generator used a zero-day target window and features strictly before 1 September. The evaluator compared our rankings with purchases from 1 September through 30 October.

### Why study a group of only sixteen?

**Dinh Thi Hong Anh.** Our original June study covered 5,943 short histories, with 150 buyers in the outcome window. GSB selected more active buyers at a later cutoff. We kept our original rule to test the same question. Sixteen cases limit the strength of the official evidence.

### Why keep Qwen when the official template scores higher?

**Valerii Bobrov.** We fixed the named Qwen method before the official evaluation. It led the two Qwen variants in June. We kept that decision and report the stronger official template beside it. Switching after seeing September scores would use the test for selection.

### Can you give another real ranking example?

**Dinh Thi Hong Anh.** In my 100-user pilot, one investor later bought Piraeus and Ellaktor. The latest-only template ranked Piraeus first, the full template ranked it third and Qwen ranked it fourth. All three top tens missed Ellaktor. That case shows how target position changes nDCG when hit counts agree.

### Did the unsupported IDs cause the lower score?

**Dinh Thi Hong Anh.** The June pilot recorded three affected users among one hundred valid profiles. The outputs were kept. The individual raw replies are unavailable for fresh inspection, and the audit did not isolate their effect on ranking.

### Why is the gap so small across all 433 users?

**Valerii Bobrov.** The other 417 investors have zero paired difference. The mean gap for the sixteen is −0.014428. Multiplying it by 16 divided by 433 gives −0.000533 overall. The 95% interval reaches zero.

### What was the cost of the official model run?

**Valerii Bobrov.** We chose the named Qwen profile on the June development set. The final model was Qwen3-1.7B Q8_0, with 1.72 billion parameters. The CPU run took 74.65 seconds. Eight unique prompts covered 16 investors, with zero fallbacks.

### How can the rankings change but the scores stay tied?

**Valerii Bobrov.** Among 16 short histories the ordered lists changed for all 16 and membership changed for 14. nDCG rewards only relevant targets inside the top ten. The paired score was lower for one investor and equal for the other 15. The other 417 received identical rankings by design.

### Official run record

Commit 5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9. The files Team_Final/results/evaluator_team.json and evaluator_control.json give the exact scores. The matching prediction files are Team_Final/predictions.csv and Team_Final/results/matched_control.csv.
