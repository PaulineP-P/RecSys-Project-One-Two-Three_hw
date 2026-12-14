# FAR-Trans defence script

Team One Two Three. The nine slides take 7 minutes, including speaker handovers. Reserve the final 3 minutes for questions.

## 1. The research question

**0:00–0:30 · Dinh Thi Hong Anh**

Imagine an investor who has bought just one stock. Could a short profile help us recommend assets they will buy over the following month? We tested this on FAR-Trans. We give each investor ten recommendations and score them against every distinct eligible asset they buy during the evaluation window. Polina will show what the language model sees.

## 2. What the language model does

**0:30–1:15 · Polina Panasenkova**

Three was the median number of prior buys among June investors. We studied everyone with one to three purchases in their full history, including repeats. The template lists the counts, names and catalog fields directly. Qwen3 summarizes those same facts in up to sixty words.

Each version becomes a search query. TF-IDF gives rare catalog words more weight. A cosine score measures how closely each asset description matches the profile. Sorting all 767 scores gives ten eligible asset IDs per investor.

## 3. What one investor's text looks like

**1:15–2:00 · Polina Panasenkova**

Here is one actual June example. The investor bought Aegean Airlines stock once. The catalog describes a large-cap stock in the Industrials sector and the Airlines industry, on market XATH. The template keeps these fields and their labels. The quotation is what Qwen returned.

Notice where the recommendations first appear. The model has finished writing by this point. The scorer puts Aegean stock first, followed by a different security, the airline's corporate bond. Both profiles give that order. They start to disagree at rank three.

## 4. June ranking results

**2:00–2:50 · Polina Panasenkova**

Now look at predictions for everyone. Only 150 of 5,943 investors bought an eligible asset in June. The others score zero for every method. Our measure, nDCG at ten, gives more credit when an asset the investor later buys appears closer to the top.

Latest Buy, which starts with the investor's most recent purchases, ranked highest. Qwen's lead over the template was about 0.00015. We resampled the same investors for both methods. The interval includes zero, so this run gives us little evidence that rewriting the same facts helps.

## 5. Asset names and repeat purchases

**2:50–3:40 · Polina Panasenkova**

We then removed asset names from the profile inputs. The asset catalog still contained the names. Both profiles lost accuracy. Qwen fell by nearly twenty-four percent. Its top ten found 54 of 64 repeat purchases, down from 63. It found 21 of the 124 first-time purchases in either condition.

The two named profiles recovered the same number of targets in each group. Their scores could still differ because the hits could come at different ranks or for different investors. The latest-buy rule found every repeat and 29 new purchases. Anh will show what a separate pilot tells us about retaining history.

## 6. An independent history-length check

**3:40–4:30 · Dinh Thi Hong Anh**

My pilot used a different Qwen model and a fixed group of 100 investors. Eleven bought an eligible asset. The full-history template scored 0.0296, followed by Qwen at 0.0110. Cutting the template to one purchase gave 0.0061. For these investors, keeping their earlier purchases helped.

I also counted a separate kind of error. The audit recorded three profiles out of a hundred that cited an asset identifier missing from the input. All hundred passed the format check. We cannot isolate how those three affected ranking. Valerii traced one purchase all the way down the ranked list.

## 7. The target at rank 25

**4:30–5:15 · Valerii Bobrov**

This investor had bought a balanced fund and a corporate bond. On June second they bought a money-market fund. With my fixed template, that fund was 171st in the catalog. A Qwen profile moved it to 25th.

That is a real change, but top-ten scoring gives it zero credit. Even a perfect tie-break would leave it at rank 24. I kept all the recommendations fixed when I extended the window from 30 to 90 days. The two methods tied on both windows, with 11 buyers in the first and 20 in the second.

## 8. The official GSB result

**5:15–6:20 · Valerii Bobrov**

In September, the official test covered 433 active investors. Each bought at least three distinct eligible assets during the next sixty days, so everyone contributes a score. We fixed our route before evaluation. Sixteen investors had one to three prior purchases. They got either a named Qwen profile or the matched template. Both methods used Latest Buy for the other 417.

The official evaluator scored our submitted Qwen method at 0.502285 and the matched template at 0.502818. Plain Latest Buy scored 0.501732. Look at the first two rows to isolate the rewrite. Our method also scored above the course asset Encoder, but it shares the Latest Buy rule for most users. That gap cannot establish a benefit from generating text.

## 9. What the evidence supports

**6:20–7:00 · Valerii Bobrov**

In June, keeping asset names helped both profiles. On the official test, the rewrite changed every short-history list. Fifteen of those investors had identical scores and one scored lower with Qwen. For this short-history group and this TF-IDF ranker, we found no clear benefit from rewriting the same facts. Other ways of using an LLM remain open questions. Thank you.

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

### Does Qwen help when names are removed?

**Polina Panasenkova.** In June, Qwen without names exceeded the template without names by 0.00160, with a paired 95% interval from 0.00081 to 0.00249. Both scored below their named versions. This answers a different question from the named Qwen versus named template comparison.

### Can you give another real ranking example?

**Dinh Thi Hong Anh.** In my 100-user pilot, one investor later bought Piraeus and Ellaktor. The latest-only template ranked Piraeus first, the full template ranked it third and Qwen ranked it fourth. All three top tens missed Ellaktor. That case shows how target position changes nDCG when hit counts agree.

### Did the unsupported IDs cause the lower score?

**Dinh Thi Hong Anh.** The June pilot recorded three affected users among one hundred valid profiles. The outputs were kept. The individual raw replies are unavailable for fresh inspection, and the audit did not isolate their effect on ranking.

### What would you test next?

**Valerii Bobrov.** We would freeze the next comparison in advance and score first-time purchases separately across additional cutoffs. The June sample had 124 new targets. That test would show whether a method helps discovery after we separate it from repeat buying.

### What was the cost of the official model run?

**Valerii Bobrov.** We chose the named Qwen profile on the June development set. The final model was Qwen3-1.7B Q8_0, with 1.72 billion parameters. The CPU run took 74.65 seconds. Eight unique prompts covered 16 investors, with zero fallbacks.

### How can the rankings change but the scores stay tied?

**Valerii Bobrov.** Among 16 short histories the ordered lists changed for all 16 and membership changed for 14. nDCG rewards only relevant targets inside the top ten. The paired score was lower for one investor and equal for the other 15. The other 417 received identical rankings by design.

### Official run record

Commit 5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9. The files Team_Final/results/evaluator_team.json and evaluator_control.json give the exact scores. The matching prediction files are Team_Final/predictions.csv and Team_Final/results/matched_control.csv.
