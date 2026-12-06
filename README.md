# ShelfSignal + ShelfEvidence (Zenith'2k26 — Retail RT-01)

Demand-adjusted phantom stock-out detector and Top-20 daily shelf-check ranker with store/sibling-SKU peer normalization and deterministic evidence cards.

> **Honest Scope & Status Notice**
> - **Synthetic Data & Targets:** All local datasets and the `S01/SKU-104` worked example are deterministic synthetic fixtures. The 70% `Precision@20` target and `₹72,800/store/year` gross-profit figure are unmeasured development targets/illustrative scenarios—not observed retail results.
> - **Build Status:** **Milestone 1 (Scaffolding, Canonical Contracts, Config, and Deterministic 90-Day Fixture Generator) is complete and verified.** Milestones 2–6 (demand/peer scoring engine, SQLite persistence, Streamlit dashboard, and AWS batch stubs) are actively being implemented for the 36-hour offline build.
> - **Local Prototype Limits:** Designed for local offline execution without cloud credentials, LLM API keys, or authentication layers.

---

## 1. The Problem & Engineering Approach

Retail inventory systems frequently report positive on-hand stock (`on_hand_qty > 0`) for shelves that are physically empty due to misplacement, damage, or shrink. Store staff only have morning capacity for **at most 20 physical shelf checks per store per day**.

A naive `"zero sales for 3 days"` rule floods those 20 slots with normal slow-moving SKUs and store-wide quiet days (rain, local holidays). **ShelfSignal** ranks eligible positive-stock SKUs by how statistically unusual their recent zero-sales streak is under expected demand adjusted for peer store/category activity. **ShelfEvidence** renders fixed, auditable reason cards and sales-vs-stock charts directly from the scoring inputs—no generative text.

### System Architecture

```mermaid
flowchart TD
    A["Daily Feeds (Sales, Inventory, Promos, Masters)"] --> B["Schema Adapter & < T Date Cutoff"]
    B --> C["Input Quality Gate (Freshness & >=95% Coverage)"]
    C -- "STALE / INCOMPLETE / INVALID" --> F["Suppress New Alerts + Serve Dated Fallback"]
    C -- "FRESH" --> D["Pre-Streak Demand Model (28d History, Weekday, Promo, Gap)"]
    D --> E["Store & Sibling-SKU Peer Normalizer"]
    E --> G["Zero-Streak Anomaly Scorer (A = sum lambda_adj)"]
    G --> H["Per-Store Top-20 Ranker (Deterministic Tie-Break)"]
    H --> I["ShelfEvidence Deterministic Card + 30d Chart"]
    I --> J["Manager Physical Check & SQLite Outcome Log"]
```

### Core Mathematical & Safety Invariants

1. **Strict Time-Safety (Zero Leakage):** Scoring morning `T` uses only records with business dates `< T`. Each candidate's 28-day demand baseline and peer historical baselines are computed strictly prior to that candidate's zero-sales streak start (`start = T - n`), preventing an active stock-out from diluting its own baseline.
2. **Missing Rows Are Not Zeros:** Absent rows reduce store coverage and break streak observation; they are never silently coerced to `0` units sold. Stores failing freshness (`max_date < T-1`) or coverage (`< 95%` of active pairs) are quarantined with an explicit fallback banner.
3. **Anomaly Score vs. Phantom Probability:**
   - Adjusted expected demand on streak day $d$: $\lambda_{d,\text{adj}} = \hat{\lambda}_{i,d} \cdot m_{\text{peer},d}$
   - Model probability of zero sales across $n$ days: $P(\text{zero}) = \exp\!\left(-\sum_{d=1}^{n} \lambda_{d,\text{adj}}\right)$
   - Numerically stable anomaly score: $A = \sum_{d=1}^{n} \lambda_{d,\text{adj}}$ (avoids $-\ln(0)$ underflow for large $A$)
   - **Critical Distinction:** $P(\text{zero}) = 4.98\%$ does **not** mean a $95.02\%$ probability of a phantom stock-out; it measures how unusual the observed sales silence is under the demand model.
4. **Modeled Units at Risk:** $\sum \lambda_{d,\text{adj}}$ is displayed only for `GOOD`-history candidates and explicitly labeled as *"Modeled demand — not confirmed lost sales."* Weak-history candidates withhold this estimate.

---

## 2. Key Engineering Decisions & Rejected Alternatives

| Decision Area | Chosen Approach | Rejected Alternative | Concrete Engineering Reason |
| :--- | :--- | :--- | :--- |
| **Core Scoring** | Demand-adjusted statistical ranker | Supervised LightGBM from day 1 | Ground-truth labels are hidden in RT-01; training on unavailable labels is an unsupported assumption. A clean `supervised_hook` interface is reserved if verified labels are later supplied. |
| **Explanations** | Deterministic template from scoring inputs (`ShelfEvidence`) | LLM agent / generative summary | Inputs are structured and outputs are numerical; LLMs add latency/cost and can hallucinate unsupported causes (e.g., claiming theft without evidence). |
| **Data Movement** | Scheduled daily batch | Real-time Kafka streaming | Input feeds are daily POS and inventory snapshots. Streaming adds operational overhead with zero accuracy benefit for morning shelf checks. |
| **Alert Rule** | SKU-specific baseline + store/sibling peer normalization | Global `"zero sales for N days"` rule | A 3-day gap is normal for a slow seller or a rainy day, while a 1-day gap can be anomalous for a high-velocity SKU. |

---

## 3. Quickstart (Currently Runnable — Milestone 1)

**Prerequisites:** Python `3.11+` (verified on Python `3.13.7` with pinned `3.11+`-compatible wheels).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install package in editable mode with test dependencies
python -m pip install -e ".[test]"

# 3. Generate deterministic 90-day synthetic fixture (seed=42)
python scripts/generate_fixture.py \
  --output-dir data/synthetic \
  --labels-path data/evaluation/ground_truth_labels.csv \
  --seed 42 \
  --scoring-date 2026-12-06

# 4. Run verification test suite
python -m pytest -v tests
```

### Verified Fixture Output (Seed 42)
- **Universe:** 5 stores (`S01..S05`), 120 SKUs (`SKU-001..SKU-120`), 600 active pairs, 90 days (`2026-09-07` to `2026-12-05`).
- **Planted Test Scenarios:**
  - `S01 / SKU-104` (**Calibration Case**): 3 consecutive zero-sales days (`Dec 3–5`), recorded stock `6`, expected `1.0/day`, peer index `1.0x` → `P(zero) ≈ 4.98%`, `Anomaly Score = 3.0`, modeled `3.0` units at risk.
  - `S02` & `S03`: Planted multi-day and day-1 phantom stock-outs plus controlled slow movers (`SKU-098..SKU-107`).
  - `S04`: Quiet store day (`Dec 5`) for testing peer-normalization false-positive suppression.
  - `S05`: Missing `Dec 5` feed (120 rows removed → `53,880 / 54,000` rows) to test stale-feed quarantine and dated fallback.
- **Label Isolation:** Ground-truth labels (`54,000` rows) are written strictly to `data/evaluation/ground_truth_labels.csv` and are never opened by inference sources.

---

## 4. Schema Adapter & Official Dataset Readiness

Raw CSV ingestion is decoupled from core scoring via `config/schema_map.yaml`. Each canonical field maps to a raw column header, with explicit fallback rules:
- **Missing `category`:** Falls back to store-level peer normalization with an explicit flag.
- **Missing `promo_flag`:** Sets `promo_known=False` and applies neutral multiplier `1.0`.
- **Missing `unit_price` / `gross_margin`:** Disables monetary displays and reports modeled units only.

> **Organizer `evaluate.py` Caveat:** Official organizer CSVs and `evaluate.py` have not yet been inspected. Once released, column mappings will be updated in `config/schema_map.yaml` and any required submission formatter will be added without modifying core scoring math.

---

## 5. Illustrative Annual Recovery Formula

For business-impact sizing (explicitly separated from detection metrics):

$$\text{Annual Gross Profit Recovered} = \text{Confirmed Fixes/Week} \times \text{Incremental Units/Fix} \times \text{Gross Profit/Unit} \times 52 \times \text{Stores}$$

- **Default Illustrative Scenario:** $10 \times 7 \times \text{₹}20 \times 52 \times 1 = \text{₹}72{,}800\text{ / store / year}$ *(before inspection and operating costs; illustrative assumptions only).*

---

## 6. Repository Structure

```text
shelfsignal-rt01/
├── pyproject.toml                 # Package metadata, setuptools src-layout, [test] extra
├── requirements.txt               # Pinned runtime and test dependencies
├── config/
│   ├── schema_map.yaml            # Declarative CSV column & timezone mapping
│   └── settings.yaml              # Bounded scoring, peer-norm, and quality-gate parameters
├── src/shelfsignal/
│   ├── contracts.py               # Frozen dataclasses, enums, and validation errors
│   ├── settings.py                # Typed configuration loader
│   └── sources.py                 # LocalCSVSource + explicit S3CSVSource interface stub
├── scripts/
│   └── generate_fixture.py        # Byte-for-byte deterministic synthetic retail simulator
├── tests/
│   └── test_fixture_integration.py # Reproducibility, S05 removal, and label-isolation gate
└── IMPLEMENTATION_LOG.md          # Concise milestone gate log
```

---

## 7. AWS Production Scale-Out Path (Planned — Milestone 6)

The local MVP runs on CSV + SQLite + Streamlit with zero cloud dependencies. The documented production architecture maps cleanly to AWS batch primitives:
- **Storage:** Partitioned S3 raw/curated lake (`s3://<bucket>/raw/dt=YYYY-MM-DD/`).
- **Compute:** EventBridge Scheduler (`05:30 Asia/Kolkata`) triggering an ECS Fargate batch task (`python scripts/run_batch.py`).
- **Persistence & Ops:** RDS PostgreSQL preserving SQLite's relational constraints, Secrets Manager for credentials, and CloudWatch freshness/failure alarms.

---

## 8. Attribution & AI Disclosure

- **Team:** FusionX (Zenith'2k26 — Retail Track `RT-01`)
- **AI Tools Used:** ChatGPT and Gemini were used for architecture critique, PRD refinement, slide editing, and Milestone 1 scaffolding/test implementation. All mathematical invariants, fixture verification, and final code review are owned by the team.