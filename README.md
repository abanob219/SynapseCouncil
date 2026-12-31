# SynapseCouncil

**Twenty cooperating agents. One shared, measurable learning loop.**

SynapseCouncil is an offline knowledge-retrieval research laboratory, implemented with Python and a small C++20 ranking engine. It explores how specialized agents can pool different retrieval signals, learn a better ranking policy, and review one another's proposals before adopting a change. It does not run a large language model or autonomously rewrite its source code.

## Quick start

Requires Python 3.10+, GNU Make, and a C++20 compiler. No account, internet access, API key, external package, or GPU is needed.

```sh
make
make test
make demo
python3 council.py --query "Which classifier uses smoothed count probabilities?"
```

Open `report.html` in a browser to inspect the complete agent message trace. `report.json` is machine-readable. The answer command returns a short learning card and a source URL, or abstains when the evidence score is too low. Use the source to independently verify the explanation.

## Architecture

```mermaid
flowchart TD
  Source[Reviewed cards] --> Librarian --> Provenance --> Partitioner
  Partitioner --> Lexical & Title & Character & Keyword & BM25
  Lexical & Title & Character & Keyword & BM25 --> Learners[Coordinate / RandomSearch / Perceptron / ExpertMix]
  Learners --> PeerBlend
  Learners & PeerBlend --> Reviews[Engineering / Arrays / Models / Robustness]
  Reviews --> Selector --> Gatekeeper --> Reporter
  Reporter --> Trace[JSON and dashboard]
```

| Team | Agents | Purpose |
|---|---|---|
| Knowledge | Librarian, Provenance, Partitioner | Load reviewed cards, fingerprint corpus, isolate query splits |
| Retrieval | Lexical, Title, Character, Keyword, BM25 | Five complementary relevance signals |
| Learning | Coordinate, RandomSearch, Perceptron, ExpertMix, PeerBlend | Generate alternative ranking weights; blend peers |
| Review | EngineeringReview, ArrayReview, ModelReview, RobustnessReview | Evaluate proposals independently by topic and abstention |
| Governance | Selector, Gatekeeper, Reporter | Pick eligible candidate, reject regressions, report holdout |

Each role performs a bounded deterministic operation within the coordinator; these are 20 logical software agents, not 20 independent LLM services. Trace messages declare their dependencies and record the actual outputs. The C++ executable implements weighted stable ranking and is exercised against the Python reference. The reference is used for fitting.

## Learning and promotion

1. Build five normalized features for each query/card pair.
2. Train four independent candidates on the training query set: coordinate search, seeded random search over the simplex, a non-negative pairwise margin learner, and multiplicative expert weighting. The fifth candidate blends the four learned proposals.
3. Review candidates against the separate validation set. A candidate must strictly improve aggregate mean reciprocal rank against the lexical baseline, not reduce MRR in any of the three validation domains, and pass the unknown-question checks.
4. Select the best eligible candidate or retain the baseline; never promise improvement. Report the final held-out set only after selection. MRR is the average inverse position of the correct card; top-1 is the fraction ranked first.
5. Inspect `report.json` and approve source/fixture changes before another experiment. Keep a new blind test set for genuine repeated experiments; do not tune against a previously inspected holdout.

The bundled run uses 10 curated documentation cards and 30 manually authored query fixtures. In the seed-42 demonstration, validation MRR changes from 0.950 to 1.000, with top-1 from 90% to 100%. Held-out MRR remains 0.950 and top-1 remains 90%; this is **not evidence of generalization improvement**. The experiment is deliberately tiny and illustrative.

## Extend the learning library

The supplied knowledge is original educational paraphrase of reviewed official documentation, cited directly in `corpus.json`. Cards come from the [Python](https://docs.python.org/3/), [NumPy](https://numpy.org/doc/stable/) and [scikit-learn](https://scikit-learn.org/stable/) ecosystems. No upstream source code is embedded or executed.

1. Review a reliable primary open-source document and its license.
2. Write a short original lesson, source URL, topic and keywords. Add a unique card ID.
3. Write distinct train, validation and held-out questions; do not duplicate questions or use future test results for training.
4. Save a new reviewed JSON corpus and run `python3 council.py --corpus reviewed.json --out experiment.json`.
5. Compare the validated report. Adding new source domains requires a deliberate code review; the default loader permits only the three official domains above. A source URL is provenance metadata, not an automatic verification of truth.

There is no automatic browsing, downloading, executing upstream code, external tool access, self-modification, credential storage, or unattended deployment. The system learns ranking weights and expands a human-reviewed knowledge index, not general intelligence. Query relevance is not a factual confidence probability.

## Tests

`make test` verifies the twenty roles and dependency graph, split separation, determinism, normalized weights, conservative promotion, abstention, malformed metadata, dashboard output and C++/Python ranking parity. The supplied evaluation set is an authored fixture, not an independent real-world benchmark.

## Files

- `council.py`: orchestrator, five ranking signals, five optimization methods, peer review, and report.
- `native.cpp`: bounded C++20 weighted ranker.
- `corpus.json`: source-linked learning cards and distinct evaluation queries.
- `test_council.py`: automated checks.
- `report.html`, `report.json`: reproducible example report.

Educational AI-assisted prototype. Free to run.

## Bounded background research cycles

Run the local scheduler on your own machine to automatically check the approved corpus for updates every hour, with a maximum of 24 cycles:

```sh
python3 cycle.py --corpus corpus.json --state research-state --cycles 24 --interval 3600
```

On startup it evaluates a new corpus snapshot, stores the model weights and a versioned report, and skips any already-processed snapshot. On each change, it rejects reused validation or holdout queries and evaluates a candidate against the previous approved ranking policy on the new validation set. It only promotes improvements passing the same per-domain and abstention checks. State is atomically checkpointed locally. For a new experiment use genuinely new questions, not cosmetic paraphrases of old ones; the duplicate check only detects exact normalized text. The scheduler does not crawl the web, modify code, start new processes, or deploy anything. It must be started by the owner, on a running machine; Ctrl+C stops it. The interval and number of cycles are bounded. Only run one scheduler per state directory.
