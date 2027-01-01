# Dhiraj Bhosale

I study mechanical engineering at IIT Delhi and work as a quantitative research consultant at WorldQuant. I build reinforcement learning environments and test how financial models handle missing observations, forecast horizons and information that arrives late.

[**Quantitative finance**](#quantitative-finance) · [**Three ways a time series can mislead a backtest**](finance-notes.md) · [**ML contributions**](#open-source-work-in-ml-and-ai-evaluation)

[**Precision checks in Alpaca and Uber CausalML**](https://github.com/dhiraj-satish-bhosale/dhiraj-satish-bhosale/blob/main/precision-notes.md) · Two trades shared an ID after conversion to a DataFrame. A reversed ranking scored −1.4. I traced both errors and built a script to compare the original and proposed implementations.

## Reinforcement learning environments

### [SQL Recovery Bench](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench) · Can a coding model fix a query after seeing what went wrong?

I compared Qwen2.5-Coder-0.5B and two SmolLM2 instruction models on 12 payment reconciliation tasks. Qwen solved **3 of 12**. Neither SmolLM2 checkpoint solved a task. Across the three runs, **0 of 33 retries** fixed a failed answer.

One query ignored the payments table entirely and still matched **19 of 64** extra databases because the expected answer was empty. The eight-database grader caught it. I built a [Prime Intellect Verifiers v1 plugin](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench#prime-intellect-verifiers-v1) to replay and score the model traces.

[Replay 36 episodes](https://dhiraj-satish-bhosale.github.io/sql-recovery-bench/) · [Compare the models](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench/blob/main/COMPARISON.md) · [Reproduce the scores](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench#reproduce-without-a-gpu)

### [QueueBench](https://github.com/dhiraj-satish-bhosale/queuebench) · Can an agent get every label right and still mishandle every refund?

A customer has already received a credit. An agent pays again, discovers the earlier credit, then marks the ticket resolved. The label is correct. The extra payment is still there.

I built a Python environment that checks the evidence an agent inspected, the transfers it made and the order of its actions. On **800 synthetic tickets** covering eight scenarios, a deliberately flawed pay-first script passed every label check and failed every full-history check. A tabular Q-learning agent learned to solve all eight scenarios in **3.75 actions on average**, down from five for a script that reads every record.

[Replay a ticket](https://dhiraj-satish-bhosale.github.io/queuebench/) · [Read the experiment](https://github.com/dhiraj-satish-bhosale/queuebench/blob/main/CASE_STUDY.md) · [Run the tests](https://github.com/dhiraj-satish-bhosale/queuebench#reproduce-in-a-clean-checkout)

**Available for contract work** · [Email me](mailto:dhirajbhosle2310@gmail.com) about agent environments, automated graders or evaluation QA. A small pilot can start with one workflow, synthetic cases and a reproducible report on the mistakes the grader catches.

## Open-source work in ML and AI evaluation

[Six ways an evaluation can go wrong](https://github.com/dhiraj-satish-bhosale/dhiraj-satish-bhosale/blob/main/evaluation-notes.md) covers the reproductions, tests and limitations behind six of these contributions. Each link shows the current review status.

| Project | What the fix checks |
| --- | --- |
| [PettingZoo #1628](https://github.com/Farama-Foundation/PettingZoo/pull/1628) · **Merged** | A clipped continuous action must also have a dtype the RL environment accepts. |
| [Uber CausalML #1580](https://github.com/uber/causalml/pull/1580) | Adding the same constant to every target should preserve the normalized Gini score. I verified the proposed fix against 972 small rankings, including ties. |
| [PettingZoo #1707](https://github.com/Farama-Foundation/PettingZoo/pull/1707) | Two wrappers shared a random stream. Both agents switched together in 0 of 4,096 trials. With separate streams they switched together 235 times. [Experiment](https://github.com/dhiraj-satish-bhosale/dhiraj-satish-bhosale/blob/main/evaluation-notes.md#6-check-whether-agents-can-switch-together) |
| [Nixtla utilsforecast #429](https://github.com/Nixtla/utilsforecast/pull/429) | Passing 95 instead of 0.95 for a forecast quantile can produce a negative loss. The proposed validation rejects invalid probabilities across five metrics. |
| [Prime Intellect Verifiers #3608](https://github.com/PrimeIntellect-ai/verifiers/pull/3608) | A taskset with a missing dependency should identify the missing module so users can correct the installation. |
| [JdeRobot BehaviorMetrics #760](https://github.com/JdeRobot/BehaviorMetrics/pull/760) | Empty simulator records should add zero lane invasions to the score and map. |
| [TorchEval #247](https://github.com/meta-pytorch/torcheval/pull/247) | A translation metric should ignore n-gram orders assigned zero weight. |
| [Hugging Face Evaluate #940](https://github.com/huggingface/evaluate/pull/940) | Adding the same offset to predictions and targets should preserve R². |
| [Prime Intellect Verifiers #3589](https://github.com/PrimeIntellect-ai/verifiers/pull/3589) | A UTF-8 byte order mark should have no effect on which tasks run. |
| [Prime Intellect Verifiers #3593](https://github.com/PrimeIntellect-ai/verifiers/pull/3593) | Multilingual task and judge prompts should load consistently from UTF-8 files with or without a byte order mark. |

**Robotics investigation** · In an isolated [JdeRobot recorder reproduction](https://github.com/JdeRobot/BehaviorMetrics/issues/761), one sensor event appeared in three consecutive samples. My [proposed fix and tests](https://github.com/JdeRobot/BehaviorMetrics/pull/762) check the recorded CSV for repeated crossings, idle ticks and a collision that arrives while the recorder writes a sample.

## Machine learning

[**452 translations changed. BLEU moved by 0.15.**](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/blob/main/results/research-note.md) I compared two translation checkpoints and revisited why I kept an older chess engine in play. The note includes a paired bootstrap analysis and a chess position you can try before revealing the network’s move.

### [English to Hindi translation](https://github.com/dhiraj-satish-bhosale/en-hi-transformer)

I trained a 19.7M-parameter Transformer on 1.38 million sentence pairs from the IIT Bombay corpus. Greedy decoding scored **11.95 BLEU** and **37.44 chrF** on all 2,507 test pairs. The repository includes the weights and tokenizers for CPU inference.

[Translate a sentence](https://en-hi-transformer.streamlit.app/) · [Hugging Face Space](https://huggingface.co/spaces/dhirajbhosale/en-hi-transformer) · [Training curves](https://github.com/dhiraj-satish-bhosale/en-hi-transformer#results) · [Test scores](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/blob/main/results/test.json)

### [Chess engine](https://github.com/dhiraj-satish-bhosale/chess-bot)

I combined a neural network with Monte Carlo Tree Search. The bot reached **2145 rapid** on Lichess on 18 December 2026. I kept the earlier model in play after a newer version learned from past losses but failed to improve on unseen mistakes.

[Try the chess challenge](https://dhiraj-satish-bhosale.github.io/chess-bot/) · [Watch games on Lichess](https://lichess.org/@/dhirajbhosale) · [128 training positions](https://github.com/dhiraj-satish-bhosale/chess-bot/blob/main/data/positions.csv) · [Model comparisons](https://github.com/dhiraj-satish-bhosale/chess-bot/blob/main/METHODS.md)

## Quantitative finance

### Open-source research and engineering

| Project | Finding and proposed change |
| --- | --- |
| [Alpaca #1027](https://github.com/alpacahq/alpaca-py/pull/1027) · PR | Preserve distinct large trade IDs when another symbol lacks an ID. Both regression cases failed before the fix. The patched SDK passed 1,280 offline tests. |
| [Goldman Sachs GS Quant #449](https://github.com/goldmansachs/gs-quant/issues/449) · Issue | Appending a future observation changed a past clipped value from 8.196 to 9. I reported a four-row reproduction. |
| [Goldman Sachs GS Quant #450](https://github.com/goldmansachs/gs-quant/issues/450) · Issue | Adding a flat day changed a past basket value from 150.00 to 149.50. [Run the 12 calendar and fee cases](https://github.com/dhiraj-satish-bhosale/dhiraj-satish-bhosale/blob/main/rebalance_check.py). |
| [Man Group ArcticDB #3723](https://github.com/man-group/ArcticDB/issues/3723) · Issue and verification | Reversing filter inputs changed which 01:30 timestamp the query returned when clocks turned back. I [checked another contributor’s fix](https://github.com/man-group/ArcticDB/issues/3723#issuecomment-8182216427) across 32 cases in two time zones. |
| [Microsoft Qlib #2472](https://github.com/microsoft/qlib/pull/2472) · PR | Use the observed periods consistently for compounded returns. Added six tests covering missing and zero returns. |
| [sktime Kronos #12580](https://github.com/sktime/sktime/pull/12580) · PR | Generate intermediate financial bars before selecting forecast steps 2 and 5. Checked all four price columns with a small local neural network. |
| [Mifos #835](https://github.com/openMF/mcp-mifosx/pull/835) · Draft | Handle nested banking records and skip missing account identifiers in the assistant’s suggested actions. |

[Reproductions, assumptions and test limits](finance-notes.md)

### [BlackRock Hackathon at IIT Delhi](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon)

I built a portfolio optimizer for a 50-asset simulation. It recalculates target weights each tick while enforcing a 30-holding limit and a 30% daily turnover cap. The published run includes the orders and portfolio snapshots.

[Optimizer](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon/blob/main/hackathon_agent/optimizer.py) · [Simulation results](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon/blob/main/hackathon_agent/results.json)

### [NIFTY 50 implied volatility surface](https://github.com/dhiraj-satish-bhosale/quant-finance-projects/tree/main/nifty-volatility-surface)

I used Brent’s method to solve for implied volatility from traded call prices across four weekly expiries. The surface shows how volatility varies with strike and time to expiry.

[Options data and method](https://github.com/dhiraj-satish-bhosale/quant-finance-projects/blob/main/nifty-volatility-surface/README.md) · [More finance notebooks](https://github.com/dhiraj-satish-bhosale/quant-finance-projects) · [Valuation spreadsheets](https://github.com/dhiraj-satish-bhosale/financial-valuation-projects)

---

[dhirajbhosle2310@gmail.com](mailto:dhirajbhosle2310@gmail.com)
