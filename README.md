# ResearchPilot AI

[![tests](https://github.com/Sanchitrana448/researchpilot-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitrana448/researchpilot-ai/actions/workflows/ci.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Live: https://researchpilot-ai-yw7y.onrender.com  
*(free tier, so it may take ~50s to wake outside weekday daytime)*

**Try it in one click:** open the live demo and press "Load sample corpus and run an example".

Ask a research question about a set of documents and get an answer where every claim points to a specific passage. If the evidence is thin or the sources disagree, the answer says so.

It works with no API key. Without one it uses extractive synthesis, which joins retrieved passages together with citations instead of generating new text. Set `OPENAI_API_KEY` and the next request uses LLM synthesis, with no code change. If an LLM call fails, that request falls back to extractive mode and says so: `llm_mode` becomes `fallback_extractive` and the failure is listed in `uncertainty_notes`.

## Screenshots

![ResearchPilot answer with a verified-citations banner and clickable source chips](docs/research-result.png)
*Offline extractive mode on the built-in sample corpus: every `[Sx]` marker maps to retrieved evidence, so `invalid_citations` is 0.*

## Citation checking

Many RAG demos will cite `[S3]` when there is no S3. Here the synthesis step is not trusted. After the answer comes back, a validator pulls every `[Sx]` marker out of the text and checks it against the evidence that was actually retrieved. Anything that doesn't match is flagged in `uncertainty_notes` and counted in `invalid_citations`.

The offline path can't invent a citation, because it only outputs text it took from the corpus. That is why I kept it as a real mode and not a stub.

## Pipeline

```
question
  -> planner            decompose into 3-5 sub-questions
  -> retrieval          bge-small embeddings + Qdrant vector search
  -> re-ranking         cross-encoder re-scores the top 30 candidates
  -> evidence           rank and label passages [S1..Sn]
  -> critic             scan evidence pairs for contradictions
  -> synthesis          cited answer (LLM, or extractive fallback)
  -> citation validator verify every [Sx] maps to real evidence
  -> quality control    uncertainty notes, coverage, latency
```

Each stage is a plain function that returns a dict, so the whole trace is visible in the API response.

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The first start downloads two ONNX models (about 160 MB) from the Hugging Face hub into `.model_cache/`; later starts reuse them. `python -m app.download_models` fetches them ahead of time, and the Docker build does this for you.

Then open http://localhost:8000. Docker works too:

```bash
docker build -t researchpilot .
docker run -p 8000:8000 researchpilot
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/ingest/text` | Add raw text to the corpus |
| `POST` | `/ingest/file` | Upload a `.pdf`/`.txt`/`.md` |
| `POST` | `/research` | Run the pipeline on a question |
| `GET` | `/research/{id}` | Fetch a past result |
| `GET` | `/research` | List past results |
| `GET` | `/corpus/stats` | Document and chunk counts |
| `POST` | `/sample` | Load the built-in demo corpus (idempotent) |
| `GET` | `/health` | Liveness and corpus stats |

Swagger docs at `/docs`.

**Each visitor gets their own corpus.** The API keeps a separate index and result history per session, identified by an `rp_session` cookie that the first request sets. Browsers send it automatically; from the command line, keep it with `curl -c cookies.txt -b cookies.txt ...`, otherwise every request starts a fresh, empty session. One visitor's uploads are never visible to another, and one visitor filling their corpus doesn't block anyone else. The embedding model is shared, so a session costs only its own vectors and text.

The demo is public, so the API also sets limits (each can be changed with an environment variable): at most 30 sessions at once, least recently used dropped first, and sessions idle for an hour are dropped (`MAX_SESSIONS`, `SESSION_IDLE_SECONDS`); per session, at most 500 chunks (`MAX_CHUNKS`, a full corpus returns 409) and the 50 most recent results (`MAX_RESULTS`); uploads up to 5 MB and 200,000 characters of text (`MAX_UPLOAD_BYTES`, `MAX_TEXT_CHARS`); and `top_k` between 1 and 20.

## Retrieval details

**Vector search.** Every chunk is embedded once at ingest with [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions, quantised ONNX on CPU) and stored in a [Qdrant](https://qdrant.tech/) collection. A question is embedded with BGE's retrieval instruction and matched by cosine similarity.

On [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 scientific abstracts, 300 expert-labelled test queries):

| Pipeline | NDCG@10 | Recall@100 | ms / query |
|---|---|---|---|
| BM25 keyword baseline | 0.652 | 0.873 | 15 |
| **bge-small + Qdrant (this app)** | **0.706 (+8.2%)** | **0.943** | **19** |
| + cross-encoder re-rank of top 30 | 0.701 | 0.943 | 2,743 |

The bge-small score is close to the 0.713 published for the same model, and the BM25 score is close to the 0.665 in the BEIR paper, which suggests the evaluation setup is sound. Reproduce with `python eval/beir_scifact.py`; full tables in [RESULTS.md](RESULTS.md).

**Re-ranking is off by default.** I tested a cross-encoder (ms-marco-MiniLM-L-6-v2) that re-scores the top 30 candidates. On SciFact it did not beat vector search alone, and it took about 140 times as long and about 140 MB more memory. You can still turn it on locally with `{"rerank": true}`. On Render's 512 MB free tier it is refused so the instance doesn't run out of memory.

**Refusing off-topic questions.** Before the planner's sub-questions are searched, the user's own question must clear a topic gate (best-match similarity 0.55). I added this check after finding a bug on the live demo: the offline planner's template sub-questions ("what evidence supports or contradicts claims about ...") matched the RAG sample documents by themselves, so a question about repotting an orchid came back with "evidence". Within a search, passages below 0.50 similarity or more than 0.15 below the best match are dropped. On my hand-written check set, all 48 real questions are answered and all 26 off-topic questions are refused.

Two more details:

**Duplicate chunks are dropped at ingest.** If the same paragraph appears in two uploaded documents, it gets indexed once. Without this, the same passage quoted twice would look like two independent sources agreeing.

**Ranking uses more than cosine similarity.** It fetches `top_k * 3` candidates, then orders them by `0.85 * relevance + 0.15 * source_quality`, where source quality is a crude heuristic on the source name (`.gov`/`.edu`/arxiv score higher than an anonymous paste). Replacing it with a real domain-authority or recency model would be a small change.

## Tests

```bash
pip install -r requirements-dev.txt   # adds pytest
pytest tests/ -v
```

There are 42 tests, in three groups.

The first 15 need the models and cover:
- chunk windowing and overlap, index add and search, and duplicate removal
- the full offline pipeline end to end
- the zero-document case, which should return no evidence and refuse to answer
- the sample endpoint being idempotent
- every eval question retrieving its expected source with zero invalid citations
- the contradiction critic ignoring overlap made only of stopwords
- vector search finding a reworded question that shares no words with its passage
- off-topic questions retrieving nothing, including through the full pipeline
- the re-ranker adding its score, the API reporting the models and honouring the `rerank` flag, and re-ranking being refused where memory is too small

The 13 in `tests/test_limits.py` run without downloading any model. They cover the API limits above, the corpus staying unchanged when a document is rejected or embedding fails, an LLM failure being reported and not hidden, and twelve simultaneous uploads keeping every vector matched to its own chunk. Before ingest was locked, that last test showed 7 of the 12 chunks pointing at the wrong vector.

The 14 in `tests/test_sessions.py` also run offline. They check that two visitors never see each other's uploads or results, one full corpus doesn't block another visitor, `/health` doesn't create a session, the least recently used session is dropped at the cap, idle sessions expire, malformed or unknown cookies get a fresh session, and `/sample` loads all of the sample or none of it when a session is nearly full.

## Evaluation

```bash
pip install -r requirements-bench.txt
python eval/beir_scifact.py   # public benchmark, ~15-30 min on a laptop CPU
python eval/run_eval.py       # pipeline eval + paraphrase check, writes RESULTS.md
```

`beir_scifact.py` downloads BEIR SciFact from the Hugging Face hub and scores BM25, vector search, and vector search + re-ranking with NDCG@10, Recall@10 and Recall@100. `run_eval.py` runs the 8-question pipeline eval (CI fails on any invalid citation) and the paraphrase and refusal check, and collects everything into [RESULTS.md](RESULTS.md).

## Limitations

- Vector search can still miss a reworded question: on the hand-written paraphrase set, the right passage is ranked first about 6 times in 10 and in the top three about 9 times in 10.
- The cross-encoder re-ranker (trained on web search queries) helped on neither SciFact nor the paraphrase set, and it scores reworded but correct matches almost as low as off-topic ones. A re-ranker trained on scientific text is the next thing to try.
- The topic gate and similarity floors were chosen on a small hand-written set (the gap between on-topic and off-topic scores there is narrow: 0.57 vs 0.52), so an unusual off-topic question can still slip through or a loosely worded real one be refused.
- The contradiction detector is a negation heuristic: it looks for evidence pairs sharing 6+ terms where one contains a negation word and the other doesn't. It catches blunt "X causes Y" vs "X does not cause Y" pairs and nothing subtler. I tuned it to stay quiet instead of catching everything, because a noisy critic is worse than none.
- The index is in-memory. Restart and the corpus is gone; Qdrant's server mode would fix that with a constructor change.
- Sessions live in memory, so a restart or a deploy clears every visitor's corpus, and with more than 30 visitors at once the least recently active one loses theirs. Ingest within a session is serialised by a lock, so one visitor's uploads wait for each other.
- Source-quality scoring is a hardcoded domain list, not a real model.

## Stack

Python, FastAPI, Qdrant (vector database), bge-small-en-v1.5 embeddings and an ms-marco MiniLM cross-encoder run as ONNX through fastembed, pypdf, Pydantic, Docker, pytest. The LLM layer targets the OpenAI Chat Completions shape, so any compatible endpoint works.
