# AI Contract Clause Extractor

**Python · LLM API (Claude / OpenAI) · scikit-learn · Pandas · Streamlit**

A contract review tool for legal and knowledge management teams. It reads a commercial contract, finds **10 high-impact clauses**, extracts the exact text, and produces a **review report that flags what an attorney should look at first**, such as a missing liability cap or a change-of-control trigger.

It's trained and evaluated on **[CUAD](https://www.atticusprojectai.org/cuad)**, 510 real commercial contracts from SEC filings with clauses labeled by attorneys. Two approaches are compared on CUAD's official 102-contract test set:

1. **Baseline:** TF-IDF + logistic regression, trained on the other 408 contracts
2. **LLM extractor:** a large language model that quotes clauses verbatim, with every quote checked against the contract so invented text never reaches the reviewer

---

## Clauses extracted

| Clause | Flagged when | Risk |
|---|---|---|
| Governing Law | Missing | Medium |
| Cap On Liability | Missing | High |
| Uncapped Liability | Present | High |
| Change Of Control | Present | High |
| Non-Compete | Present | High |
| Termination For Convenience | Present | Medium |
| Exclusivity | Present | Medium |
| Anti-Assignment | Present | Info |
| Renewal Term | Present | Info |
| Audit Rights | Present | Info |

The risk rules live in [`src/clausex/config.py`](src/clausex/config.py) and are easy to adapt to a firm's own review playbook.

## Results

### Baseline (TF-IDF + logistic regression), CUAD test set, 102 contracts

| Clause | Contracts with clause | Precision | Recall | F1 | Location accuracy |
|---|---:|---:|---:|---:|---:|
| Governing Law | 83 | 0.99 | 0.99 | **0.99** | 0.98 |
| Anti-Assignment | 72 | 0.97 | 0.94 | **0.96** | 0.97 |
| Cap On Liability | 44 | 0.98 | 0.93 | **0.95** | 0.98 |
| Audit Rights | 38 | 0.90 | 0.92 | **0.91** | 0.97 |
| Renewal Term | 26 | 0.73 | 0.92 | **0.81** | 1.00 |
| Non-Compete | 23 | 0.79 | 0.83 | **0.81** | 1.00 |
| Exclusivity | 33 | 0.96 | 0.70 | **0.81** | 0.91 |
| Termination For Convenience | 29 | 0.59 | 0.90 | **0.71** | 1.00 |
| Change Of Control | 26 | 0.88 | 0.54 | **0.67** | 0.93 |
| Uncapped Liability | 13 | 0.47 | 0.69 | **0.56** | 1.00 |
| **All clauses (micro)** | **387** | **0.87** | **0.88** | **0.87** | **0.97** |

![Baseline F1 by clause](docs/images/f1_baseline.png)

**What the numbers show:**
- Standard, consistently worded clauses (governing law, assignment, liability caps) are close to solved, even with a simple model.
- The hard clauses are the **nuanced** ones. "Uncapped liability" is usually a carve-out inside a liability cap section, and change-of-control language varies widely. Keyword-based models struggle with these, which is where an LLM that reads the clause in context should add the most value.
- The baseline returns a whole paragraph, so its location accuracy is generous. The LLM extractor returns the exact sentences.

### LLM extractor

                clause  baseline_f1  baseline_location  llm_anthropic_f1  llm_anthropic_location
                Governing Law        0.988              0.976             0.988                   1.000
            Anti-Assignment        0.958              0.971             0.958                   0.986
          Change Of Control        0.667              0.929             0.836                   0.913
    Termination For Convenience        0.712              1.000             0.747                   1.000
               Cap On Liability        0.953              0.976             0.753                   1.000
             Uncapped Liability        0.562              1.000             0.272                   1.000
                    Non-Compete        0.809              1.000             0.778                   0.905
                    Exclusivity        0.807              0.913             0.904                   0.970
                   Renewal Term        0.814              1.000             0.781                   0.960
                   Audit Rights        0.909              0.971             0.900                   0.944
            ALL CLAUSES (micro)        0.873              0.974             0.821                   0.975

![LLM F1](docs/images/f1_llm_anthropic.png)

The LLM beat the baseline on a few clauses, most clearly Change of Control, where its score rose from 0.667 to 0.836. It did worse on Uncapped Liability, dropping from 0.562 to 0.272, though it still found the right passage every time (location score of 1.000).

Overall, the baseline is still ahead (0.873 vs. 0.821), but both methods are about equal at finding where clauses are (0.974 vs. 0.975).

## How it works

```
contract text
   │
   ├── Baseline: split into paragraph chunks → TF-IDF → one logistic regression per clause
   │             → contract has clause if best chunk score ≥ tuned threshold → return that chunk
   │
   └── LLM:      full contract + clause definitions → JSON {clause: {present, quotes}}
                 → grounding check: keep only quotes found verbatim in the contract
                 → responses cached so reruns are free
   │
   ▼
clause table (searchable)  +  review flags (risk rules)  +  evaluation vs. attorney labels
```

**Evaluation:**
- **Detection:** is the clause in the contract? Precision, recall and F1 at contract level against CUAD's labels.
- **Location accuracy:** when a clause is detected correctly, does the extracted text cover at least 50% of the attorney-highlighted span?

## Quick start

```bash
pip install -r requirements.txt
pip install -e .

# 1. Baseline (no API key needed): downloads CUAD, trains, evaluates (~15 seconds)
python -m clausex.cli baseline

# 2. LLM extractor
export ANTHROPIC_API_KEY=...            # or OPENAI_API_KEY=...
python -m clausex.cli llm --limit 10    # quick trial on 10 contracts
python -m clausex.cli llm               # full 102-contract test set
python -m clausex.cli llm --provider openai

# 3. Compare approaches
python -m clausex.cli compare

# 4. Interactive app: analyze your own contract, search clauses, view accuracy
streamlit run app/streamlit_app.py
```

The full LLM run sends about 1.2M input tokens (102 contracts). With a small, fast model that costs a few dollars. Change the model with `--model` or the `CLAUSEX_ANTHROPIC_MODEL` / `CLAUSEX_OPENAI_MODEL` environment variables.

## Outputs

Each run writes to `results/<method>/`:

| File | Contents |
|---|---|
| `evaluation.csv` | Precision / recall / F1 / location accuracy per clause |
| `clause_table.csv` | Every contract × clause with the extracted text: the searchable clause table |
| `review_flags.csv` | Flags with risk level, issue and evidence text |
| `contract_risk_summary.csv` | High / Medium / Info flag counts per contract, riskiest first |

## Project structure

```
├── src/clausex/
│   ├── config.py      Clause definitions and risk rules
│   ├── data.py        CUAD download and parsing
│   ├── chunking.py    Paragraph chunking with character offsets
│   ├── baseline.py    TF-IDF + logistic regression extractor
│   ├── llm.py         LLM extractor with grounding and caching
│   ├── metrics.py     Evaluation against attorney labels
│   ├── report.py      Clause table and review flags
│   └── cli.py         Command-line interface
├── app/streamlit_app.py
├── results/           Evaluation outputs and saved baseline model
└── tests/             Unit tests (run in GitHub Actions on every push)
```

## Data and license

CUAD is © The Atticus Project and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Hendrycks, Burns, Chen and Ball, *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*, NeurIPS 2021.
The dataset isn't stored in this repo; `python -m clausex.cli download` fetches it. Code is MIT licensed.

*This is a portfolio project and not legal advice. Flags are prompts for attorney review, not conclusions.*
