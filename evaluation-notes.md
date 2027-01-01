# Six ways an evaluation can go wrong

A translation metric returned a missing score. A driving simulator recorded three lane invasions on a clean trace. A reinforcement learning wrapper returned a value the wrapped environment would reject. In each case, a small example made it possible to check the result without training another model.

These are AI-assisted pull requests. The examples describe behavior on the upstream revisions tested and the proposed corrections. The linked discussions show review and merge status.

## 1. Count events, not rows

[JdeRobot BehaviorMetrics report #759](https://github.com/JdeRobot/BehaviorMetrics/issues/759) · [Patch and tests #760](https://github.com/JdeRobot/BehaviorMetrics/pull/760/files)

Consider a one-kilometre synthetic CARLA trace with a single lane event.

```csv
x,y,lane_invasion
0,0,
500,0,Solid|Broken
1000,0,
```

On pandas 1.5.3, converting the column to strings turned missing entries into the text `nan`. The nonempty test accepted all three rows. Even a file with three blank cells produced three events per kilometre.

The patch removes missing values before text conversion and uses one set of row indices for both the rate and the map. One marked sample now gives one event at x = 500. Three cases passed under both pandas 1.5.3 and 2.3.3. The tests inspect coordinates passed to a mocked renderer. They do not run CARLA or determine whether repeated sensor reports belong to one physical event.

## 2. Ask the environment whether an action is valid

[Farama PettingZoo #1628](https://github.com/Farama-Foundation/PettingZoo/pull/1628/files)

NumPy exploration noise can promote a float32 action to float64. For a continuous Box from −1 to 1, clipping [1.2, −0.5, 0.25] produces [1, −0.5, 0.25]. Every component is in bounds. The Box still rejects a float64 array.

The regression test asks the receiving agent's own action space to evaluate the array with `contains`. It also checks the values and the original array. Both the turn-based and parallel paths failed this test before the patch. All 62 tests in the clipping and scaling modules passed after it.

## 3. Check a translation score by hand

[Meta TorchEval #247](https://github.com/meta-pytorch/torcheval/pull/247/files) · [English–Hindi Transformer](https://github.com/dhiraj-satish-bhosale/en-hi-transformer)

Compare “the cat sat down” with “the cat went outside”. Two of four unigrams match. One of three bigrams matches. The sentences have equal length. With weights [0.5, 0.5, 0, 0], the score should be √(1/6), about **0.408248**.

The implementation took the log of zero for the unmatched higher orders, then multiplied by zero. The result was NaN. Substituting a precision of one for excluded orders makes their contribution zero in log space. The unsmoothed score still falls to zero when a positively weighted order has no matches.

Both BLEU modules passed on Ubuntu with PyTorch 2.7.1 CPU, including distributed cases. This check concerns TorchEval's custom weights. It does not revise the published scores of my translation model.

## 4. Shift the baseline without changing the residuals

[Hugging Face Evaluate #940](https://github.com/huggingface/evaluate/pull/940/files)

| Common offset | Predictions before offset | Targets before offset | Original R² | Proposed R² |
| ---: | --- | --- | ---: | ---: |
| 0 | 0, .01, .01 | 0, .01, .02 | 0.5 | 0.5 |
| 1,000,000 | 0, .01, .01 | 0, .01, .02 | NaN | 0.5 |

Adding the same constant leaves all residuals and deviations from the mean unchanged. The float32 input schema erased the cent-level differences before the calculation. Storing each input as float64 costs four extra bytes per scalar and preserves those differences here. The test goes through the public loader because a direct test of the formula would miss the conversion.

## 5. Confirm which tasks ran

[Prime Intellect Verifiers #3589](https://github.com/PrimeIntellect-ai/verifiers/pull/3589/files)

A two-line exclusion file contains `t1` and `t2`. Save it with a UTF-8 byte order mark and the first entry can silently stop matching. With an index file, the same prefix can make a valid slice fail to parse. Reading with `utf-8-sig` consumes the optional signature. I checked both encodings and the 17 task-selection tests passed on Ubuntu.

## 6. Check whether agents can switch together

[PettingZoo #1707](https://github.com/Farama-Foundation/PettingZoo/pull/1707/files) · [Before](https://github.com/Farama-Foundation/PettingZoo/tree/1f174bbbe906e772c82709c7d69d1087af58e740) · [Proposed fix](https://github.com/dhiraj-satish-bhosale/PettingZoo/commit/d84b21b0197bb417caabc42f1cdec8600d9091b2)

Two agents start at action 3. Each can take action 1 or 3. When both submit NaN, the outer wrapper picks a legal replacement uniformly. The inner wrapper repeats the previous action half the time. Each agent should switch with probability ½ × ½ = ¼. If the draws are independent, both should switch together about once in 16 trials.

I ran seeds 0 through 4,095 once each on both the turn-based and parallel APIs with NumPy 2.5.5. Both APIs produced the same counts. Each row below describes one API.

| Configuration | Both stayed | Only first switched | Only second switched | Both switched |
| --- | ---: | ---: | ---: | ---: |
| Expected under independence | 2,304 | 768 | 768 | 256 |
| Original wrappers | 1,985 | 1,027 | 1,084 | **0** |
| Separate random streams | 2,274 | 777 | 810 | **235** |

The first agent switched in 25.1% of the original trials. That looked plausible on its own. The joint counts exposed the problem. Both wrappers started from the same child of the seed sequence, so the first agent’s repeat decision and the second agent’s replacement used overlapping random bits.

The proposed fix gives the replacement wrapper its own stream. The regression tests check that all four outcomes occur over a fixed set of seeds. This experiment checks the specific coupling above. Replaying earlier experiments with the patch can change which actions replace NaNs.

## What I would check in a client evaluation

Start with a small case whose answer can be calculated independently. Run it through the same input loader, wrappers, grading logic and report that the real evaluation uses. Then vary one thing that should leave the outcome unchanged. An offset, a file encoding or a different batch boundary can expose a problem that an aggregate leaderboard score hides.

[Replay a refund dispute in QueueBench](https://dhiraj-satish-bhosale.github.io/queuebench/) · [Contact Dhiraj](mailto:dhirajbhosle2310@gmail.com)
