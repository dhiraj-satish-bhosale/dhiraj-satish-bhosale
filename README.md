# Dhiraj Bhosale

I build reinforcement learning environments and test how reliably we measure model behavior. I study mechanical engineering at IIT Delhi and work as a quantitative research consultant at WorldQuant.

## Reinforcement learning environments

### [SQL Recovery Bench](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench) · Can a coding model fix a query after seeing what went wrong?

I ran Qwen2.5-Coder-0.5B-Instruct on 12 payment reconciliation tasks. It solved **3 of 12** immediately and **0 of 9** on retry. In one case it counted successful payments instead of failed ones. When told it returned six rows instead of ten, it added `LIMIT 10` and kept the same filter.

The environment grades each query on eight synthetic SQLite databases. I replayed the final answers on 64 more databases per task. All three passing queries held up. One incorrect query also passed twice, showing how a single test database can give a misleading reward.

[Replay the 12 tasks](https://dhiraj-satish-bhosale.github.io/sql-recovery-bench/) · [Inspect the model outputs](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench/blob/main/results.json) · [Reproduce the scores](https://github.com/dhiraj-satish-bhosale/sql-recovery-bench#reproduce-without-a-gpu)

### [QueueBench](https://github.com/dhiraj-satish-bhosale/queuebench) · Can an agent get every label right and still mishandle every refund?

A customer has already received a credit. An agent pays again, discovers the earlier credit, then marks the ticket resolved. The label is correct. The extra payment is still there.

I built a Python environment that checks the evidence an agent inspected, the transfers it made and the order of its actions. On **800 synthetic tickets** covering eight scenarios, a deliberately flawed pay-first script passed every label check and failed every full-history check. A tabular Q-learning agent learned to solve all eight scenarios in **3.75 actions on average**, down from five for a script that reads every record.

[Replay a ticket](https://dhiraj-satish-bhosale.github.io/queuebench/) · [Read the experiment](https://github.com/dhiraj-satish-bhosale/queuebench/blob/main/CASE_STUDY.md) · [Run the tests](https://github.com/dhiraj-satish-bhosale/queuebench#reproduce-in-a-clean-checkout)

**Available for contract work** · [Email me](mailto:dhirajbhosle2310@gmail.com) about agent environments, automated graders or evaluation QA. A small pilot can start with one workflow, synthetic cases and a reproducible report on the mistakes the grader catches.

## Open-source work in ML and AI evaluation

[Five ways an evaluation can go wrong](https://github.com/dhiraj-satish-bhosale/dhiraj-satish-bhosale/blob/main/evaluation-notes.md) covers the reproductions, tests and limitations behind these pull requests. Each link shows the current review status.

| Project | What the proposed fix checks |
| --- | --- |
| [PettingZoo #1628](https://github.com/Farama-Foundation/PettingZoo/pull/1628) | A clipped continuous action must also have a dtype the RL environment accepts. |
| [JdeRobot BehaviorMetrics #760](https://github.com/JdeRobot/BehaviorMetrics/pull/760) | Empty simulator records should add zero lane invasions to the score and map. |
| [TorchEval #247](https://github.com/meta-pytorch/torcheval/pull/247) | A translation metric should ignore n-gram orders assigned zero weight. |
| [Hugging Face Evaluate #940](https://github.com/huggingface/evaluate/pull/940) | Adding the same offset to predictions and targets should preserve R². |
| [Prime Intellect Verifiers #3589](https://github.com/PrimeIntellect-ai/verifiers/pull/3589) | A UTF-8 byte order mark should have no effect on which tasks run. |
| [Prime Intellect Verifiers #3593](https://github.com/PrimeIntellect-ai/verifiers/pull/3593) | Multilingual task and judge prompts should load consistently from UTF-8 files with or without a byte order mark. |

**Robotics investigation** · In an isolated [JdeRobot recorder reproduction](https://github.com/JdeRobot/BehaviorMetrics/issues/761), one sensor event appeared in three consecutive samples. I asked how the recorder should represent events between callbacks.

## Machine learning

[**452 translations changed. BLEU moved by 0.15.**](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/blob/main/results/research-note.md) I compared two translation checkpoints and revisited why I kept an older chess engine in play. The note includes a paired bootstrap analysis and a chess position you can try before revealing the network’s move.

### [English to Hindi translation](https://github.com/dhiraj-satish-bhosale/en-hi-transformer)

I trained a 19.7M-parameter Transformer on 1.38 million sentence pairs from the IIT Bombay corpus. Greedy decoding scored **11.95 BLEU** and **37.44 chrF** on all 2,507 test pairs. The repository includes the weights and tokenizers for CPU inference.

[Translate a sentence](https://en-hi-transformer.streamlit.app/) · [Hugging Face Space](https://huggingface.co/spaces/dhirajbhosale/en-hi-transformer) · [Training curves](https://github.com/dhiraj-satish-bhosale/en-hi-transformer#results) · [Test scores](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/blob/main/results/test.json)

### [Chess engine](https://github.com/dhiraj-satish-bhosale/chess-bot)

I combined a neural network with Monte Carlo Tree Search. The bot reached **2145 rapid** on Lichess on 18 December 2026. I kept the earlier model in play after a newer version learned from past losses but failed to improve on unseen mistakes.

[Try the chess challenge](https://dhiraj-satish-bhosale.github.io/chess-bot/) · [Watch games on Lichess](https://lichess.org/@/dhirajbhosale) · [128 training positions](https://github.com/dhiraj-satish-bhosale/chess-bot/blob/main/data/positions.csv) · [Model comparisons](https://github.com/dhiraj-satish-bhosale/chess-bot/blob/main/METHODS.md)

## Quantitative finance

### [BlackRock Hackathon at IIT Delhi](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon)

I built a portfolio optimizer for a 50-asset simulation. It recalculates target weights each tick while enforcing a 30-holding limit and a 30% daily turnover cap. The published run includes the orders and portfolio snapshots.

[Optimizer](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon/blob/main/hackathon_agent/optimizer.py) · [Simulation results](https://github.com/dhiraj-satish-bhosale/Blackrock-Hackathon/blob/main/hackathon_agent/results.json)

### [NIFTY 50 implied volatility surface](https://github.com/dhiraj-satish-bhosale/quant-finance-projects/tree/main/nifty-volatility-surface)

I used Brent’s method to solve for implied volatility from traded call prices across four weekly expiries. The surface shows how volatility varies with strike and time to expiry.

[Options data and method](https://github.com/dhiraj-satish-bhosale/quant-finance-projects/blob/main/nifty-volatility-surface/README.md) · [More finance notebooks](https://github.com/dhiraj-satish-bhosale/quant-finance-projects) · [Valuation spreadsheets](https://github.com/dhiraj-satish-bhosale/financial-valuation-projects)

---

[dhirajbhosle2310@gmail.com](mailto:dhirajbhosle2310@gmail.com)
