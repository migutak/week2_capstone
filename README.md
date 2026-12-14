# AfyaPlus RAG-Powered Agent System (Week 2 Capstone)

An audit-ready insurance-verification and clinical-routing assistant for the fictional
AfyaPlus Health. A member's message is stripped of personal data, answered by a LangChain
agent that grounds every policy fact in a LlamaIndex knowledge vault and does all arithmetic
through validated tools, and only then has the member's details put back.

```mermaid
flowchart TD
    A[Raw user input] --> B["1. Privacy masking<br/>privacy.py: PIIVault.mask()"]
    B -- "masked text only" --> C["2. LangChain orchestration core<br/>agent.py: create_agent + memory"]
    C -- tool call --> D["3. Functional tools<br/>calculate_medication_volume, calculate_bmi"]
    C -- tool call --> E["4. LlamaIndex knowledge vault<br/>search_afyaplus_manual"]
    D --> C
    E --> C
    C --> F["5. De-masking<br/>PIIVault.demask()"]
    F --> G[Grounded answer with citations]
    C -. masked turn .-> H[(logs/audit.jsonl)]
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then put your OpenAI key in .env (save as UTF-8)

python main.py ingest             # build the vector index (once; auto-rebuilds when the manual changes)
python main.py demo               # scripted 6-turn conversation exercising every component
python main.py chat               # interactive session
python main.py ask "Is dental covered on Msingi?"
pytest                            # 47 offline tests, no API key needed
```

Tested with Python 3.14, LangChain 1.6, LangGraph 1.3 and LlamaIndex 0.14.

## Repository layout

```
afyaplus_agent/
  config.py      every tunable (models, top-k, cutoff, token budget) in one place
  privacy.py     Kenyan PII masking vault and de-masking
  knowledge.py   LlamaIndex ingestion, semantic chunking, persisted index, LangChain retriever
  tools.py       the three @tool functions
  agent.py       LangChain agent, system prompt, memory, history trimming, loop limit
  pipeline.py    mask -> agent -> de-mask, plus the masked audit log
knowledge_manual/  five fictional AfyaPlus guideline documents (the RAG source)
tests/             privacy, tools and pipeline tests
main.py            CLI: ingest | ask | chat | demo
```

## Orchestration design choices

**One agent, three tools.** The agent is LangChain's `create_agent` (a tool-calling ReAct
loop on `gpt-4o-mini`, temperature 0). It has exactly three tools with distinct jobs, so the
model never has to choose between overlapping tools:

| Tool | Job | Guarding |
|---|---|---|
| `search_afyaplus_manual` | Retrieve cited excerpts from the knowledge vault | Empty query, index or network failure → `ERROR:` string; no match → `NO_GROUNDED_CONTEXT` |
| `calculate_medication_volume` | mg/kg × kg ÷ mg/mL, optional max-dose cap, rounded to 0.5 mL | Rejects zero, negative, NaN and implausible weights and doses |
| `calculate_bmi` | kg ÷ m² and adult category | Rejects implausible ranges, catches height given in metres |

Every tool uses the `@tool` decorator, a Pydantic argument schema whose field descriptions
the model reads, full type hints and a docstring that says when to use it. No tool raises into
the loop: failures come back as text the model can explain or correct, so one bad call cannot
crash a conversation. `pipeline.py` also wraps the whole agent run, so even an OpenAI outage
yields a safe fallback message that points to emergency services.

**Why calculations are tools.** LLMs are unreliable at arithmetic. The system prompt tells the
agent to look up reference values in the manual and then call the calculator, never to compute
doses itself.

**Grounding contract.** The system prompt requires the agent to search the manual before any
policy answer, answer only from the excerpts, cite `(source: file > section)` and say "The
AfyaPlus manual does not cover this" when retrieval is empty, so it never falls back on general
knowledge.

### RAG pipeline (`knowledge.py`)

1. **Parse:** `SimpleDirectoryReader` loads `knowledge_manual/*.md`. File paths, sizes and
   dates are excluded from embeddings and from the LLM's view, because they are noise.
2. **Chunk:** first `MarkdownNodeParser` (one node per heading, so a benefits table is never
   cut in half), then `SemanticSplitterNodeParser`, which embeds sentences and splits long
   sections where the meaning shifts (90th-percentile distance breakpoint), not at an arbitrary
   token count.
3. **Embed:** OpenAI `text-embedding-3-small`. Each chunk keeps its `file_name` and
   `header_path`, which feed into its embedding and its citation.
4. **Store:** a `VectorStoreIndex` persisted to `./storage`. On start-up the index is loaded
   from disk. A SHA-256 fingerprint of the manual is stored with it, and the index is rebuilt
   only when a document changes, so there is no repeated embedding cost.
5. **Validate:** top-k = 4, then `SimilarityPostprocessor(cutoff=0.35)` drops weak matches.
   Each surviving chunk is returned with its source, section and score.
6. **Bridge:** `AfyaPlusManualRetriever` subclasses LangChain's `BaseRetriever`, and the
   `search_afyaplus_manual` tool calls it. This is how the LlamaIndex index becomes a LangChain
   retriever tool.

### Stateful memory

A LangGraph `InMemorySaver` checkpointer stores each conversation's messages under its
session id (`thread_id`). A follow-up such as "what about on Imara?" therefore resolves against
earlier turns, and separate sessions never see each other's history or PII vault. For
production, the saver can be swapped for a Postgres or Redis checkpointer without changing
the agent.

## Token management

| Control | Where | Effect |
|---|---|---|
| History budget | `trim_history` middleware, `HISTORY_TOKEN_BUDGET = 3000` | Before each model call, older turns are trimmed (newest kept, always starting on a user message so tool-call pairs stay valid). The current turn is never trimmed. |
| Retrieval cap | `TOP_K = 4`, `MAX_CHUNK_CHARS = 1500`, similarity cutoff | Bounds the context added per search; irrelevant chunks cost nothing |
| Loop cap | `ModelCallLimitMiddleware(run_limit=6)` | A confused agent cannot loop on tools and burn tokens |
| Cheap models | `gpt-4o-mini`, `text-embedding-3-small` | Low cost per turn; both models can be overridden in `.env` |
| Metadata exclusion | `knowledge.py` | File paths and dates are not embedded or sent to the model |
| Measurement | `pipeline.py` | Input and output tokens per turn are summed from `usage_metadata` and written to the audit log |

## Compliance guardrails (Kenya Data Protection Act, 2019)

**Masking middleware (`privacy.py`).** Before anything else runs, `PIIVault.mask()` replaces:

- **Emails**, including plus-addressing and `.co.ke` domains.
- **Kenyan phone numbers** in every common local format: `+254`, `254`, `00254`, `(+254)` and
  trunk `0` prefixes; 07xx and 01xx mobile ranges plus landlines such as `020`; space, dot or
  hyphen separators (e.g. `+254 712 345 678`, `0712-345-678`, `0712 345678`, `0 712 345 678`,
  `+254 20 234 5678`).

Each value becomes a stable token (`[PHONE_1]`, `[EMAIL_1]`). The same number written two
different ways gets the same token. Medical numbers (doses, weights, KES amounts, policy and
claim references) are deliberately **not** matched; the tests check this.

| DPA principle | How the system meets it |
|---|---|
| s.25 Data minimisation | The model never needs contact details to answer, so it never receives them |
| s.41 Privacy by design | Masking is the first step of the pipeline, not an option. A second check (`contains_pii`) blocks the request if anything slipped through. |
| s.48 Cross-border transfer | OpenAI is outside Kenya; only placeholders are sent |
| Retention and audit | `logs/audit.jsonl` records each turn (masked input, PII counts, tools used, tokens, masked answer) and contains no raw PII |
| Purpose limitation | The system prompt restricts the agent to AfyaPlus support, never diagnosing, and treats user text as untrusted (prompt-injection defence) |

**De-masking output layer.** The token-to-value map lives only in the session's
`PIIVault` (process memory, never on disk or sent to the model). `PIIVault.demask()` puts
the original values back into the approved answer as the last step before it is shown.
Unknown tokens are left as they are, so the model cannot make the vault reveal anything by
guessing a token.

## Testing

`pytest` runs 47 offline tests:

- `test_privacy.py`: 16 Kenyan phone formats, 3 email styles, 6 clinical and policy strings
  that must **not** be masked, the round trip, and token stability across formats and turns.
- `test_tools.py`: correct volumes, rounding and capping; 6 invalid inputs that return
  errors instead of raising; BMI categories; citation format; the no-context and failure
  paths of the search tool.
- `test_pipeline.py`: with a stub agent, checks that the model receives only masked text, the
  user receives de-masked text, the audit log has no raw PII, an agent crash returns the safe
  fallback, and sessions are isolated.

`python main.py demo` runs a live end-to-end check: masking, a grounded cover answer, a
follow-up that depends on memory, a dose calculation, pre-authorisation rules, red-flag
routing, and an out-of-scope question that must be declined.

## Git flow

- `main` holds only the initial skeleton; all work was done on `feat-rag-agent-system` in
  semantic commits (`feat(privacy)`, `feat(rag)`, `feat(tools)`, ...).
- It is delivered to `main` through a reviewed, merged pull request.
- `.env` is git-ignored; `.env.example` documents the required variables.

## Limitations

- The knowledge manual is fictional and the dosing table is for demonstration only.
- Masking covers phone numbers and emails as the brief requires. National ID numbers and
  names are not masked, because a bare 8-digit pattern collides with policy and claim numbers.
- The in-memory checkpointer loses sessions on restart (by design for a prototype).
