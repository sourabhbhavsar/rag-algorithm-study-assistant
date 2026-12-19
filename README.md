<div align="center">

# 📚 Algorithm Study Assistant: RAG over a textbook

**A local question-answering system over Jeff Erickson's free textbook *Algorithms*, with verified citations, built one measured step at a time.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/embeddings-Ollama%20%7C%20nomic--embed--text-black)
![NumPy](https://img.shields.io/badge/vectors-NumPy-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/progress-R0%20of%20R12-blue)

*Everything runs on your machine. The book and anything derived from it stay out of Git.*

</div>

---

## 🎯 What we are making

A learner asks a question in plain language, such as *"why does Dijkstra's algorithm fail with negative edges?"*. The assistant:

1. **finds** the relevant passages in the book,
2. **answers** using only those passages,
3. **cites** chapter, section and page, and
4. says **"not covered in this book"** when the book does not address the question.

Later it is exposed as a read-only MCP tool that the agent from the [finance project](https://github.com/sourabhbhavsar/finance-agent) can call.

The goal is to **understand retrieval-augmented generation (RAG) by building it**. Every change is judged by a number, not by feel. The full plan is in [`docs/RAG_Project_Plan.pdf`](docs/RAG_Project_Plan.pdf).

## ✨ The big idea

> **Retrieval gets the right text into the prompt. Verification proves the answer came from it.**

A language model already knows a lot about algorithms, so a correct answer alone does not show that retrieval worked. The project therefore checks grounding in three independent ways: a **closed-book baseline** (the same questions with no retrieval), **verified citations**, and **counterfactual edits** to a copy of the book.

```
 question ──▶ retrieve passages ──▶ answer from them only ──▶ verify each citation
              (vector + BM25,         (local model, with         (retrieved? quoted text
               then rerank)            chapter/section cites)     present? claim supported?)
```

## 🗺️ Progress

| # | Milestone | Status |
|---|-----------|:------:|
| R0 | Setup and corpus | ✅ |
| R1 | Extraction, cleaning and chunking | ⏳ next |
| R2 | Embeddings and vector search, by hand | ⏳ |
| R3 | Retrieval evaluation and closed-book baseline | ⏳ |
| R4 | Tracing | ⏳ |
| R5 | BM25, hybrid search and reranking | ⏳ |
| R6 | Answers with verified citations | ⏳ |
| R7 | Retrieval as an MCP tool | ⏳ |
| R8 | Agentic RAG: grading and rewriting | ⏳ |
| R9 | Caching | ⏳ |
| R10 | Injection test on retrieved text | ⏳ |
| R11 | OpenSearch comparison | ⏳ |
| R12 | Gradio demo (optional) | ⏳ |

## 📊 Findings so far

**The book** (1st edition, June 2019, CC BY 4.0): 472 pages, about 1.17 million characters, 20 top-level bookmarks covering the chapters (Recursion at p.39 through NP-Hardness at p.397, plus index and front matter).

**Embedding smoke test** (`nomic-embed-text`, 768 dimensions): two sentences with the same meaning scored **0.81**; an unrelated sentence scored **0.39**. Unrelated text does not score near 0, so retrieval is judged by *ranking*, never by an absolute threshold.

**Extraction probe** (pypdf, the first extractor tried):

| Check | Result |
|-------|--------|
| Pages with glyph-name artifacts (`/one.oldstyle` instead of `1`) | 460 of 472 |
| Pages with ligatures (`ﬁrst` instead of `first`) | 444 of 472 |
| Pages using math symbols | 318 of 472 |
| Repeated headers found | none (the header text itself is glyph-name junk) |

Poppler's `pdftotext` gave clean text on the same page, so R1 starts with an extractor comparison instead of patching pypdf's output.

**Content note.** The book assumes stacks, queues, priority queues, balanced search trees, hash tables and amortized analysis, and does not cover them. Questions about those topics are "not covered" tests for abstention, not retrieval tests.

---

## 🧠 Milestone by milestone

Each milestone lists the **files added**, the **files changed**, the **major change**, **why** it was done, and a **Learning and concepts** block, so the project can be read in order.

### R0. Setup and corpus
- **Added:** `rag/pyproject.toml`, `rag/.gitignore`, `rag/src/rag/corpus.py`, `probe.py`, `embed.py`, `rag/data/SOURCE.json`, `rag/tests/` (23 tests that never need the real book), `docs/RAG_Project_Plan.pdf`
- **Changed:** nothing yet, this is the first milestone.
- **Major change:** the project can register the book with a fingerprint, report how clean its extracted text is, and confirm the embedding model works.
- **Why:** every later score (recall, citation accuracy) only means something for one exact copy of the book, and every later step depends on text extraction and embeddings working. R0 proves both before anything is built on them.

**Learning and concepts**
- **Provenance.** Every score is only meaningful for one exact version of the text, so `data/SOURCE.json` records the URL, licence, page count and a SHA-256 of the file. `verify` fails if the file ever changes.
- **Probe before you build.** Checking the extracted text first showed that the first extractor was unusable on 460 pages. Finding that now costs minutes; finding it through bad retrieval scores would cost days.
- **Vector.** An ordered list of numbers, pictured as an arrow in n-dimensional space.
- **Vectorization** is the general step of turning text into vectors. Methods include bag of words (word counts), TF-IDF (counts with common words weighted down), one-hot encoding and hashing. Those vectors capture *which words appear*, not *what they mean*.
- **Embedding.** A vector produced by a trained model so that position carries meaning: similar meanings point in similar directions. The word names both the process and its output. Embeddings are **dense** (all 768 numbers carry information); word-count vectors are **sparse** (mostly zeros). Embeddings match meaning and word counts match exact terms, which is why hybrid search uses both.
- **How embedding is called.** `ollama.embed` is a client call. It sends the text to the local Ollama server, which runs the model pulled with `ollama pull nomic-embed-text`.
- **Cosine similarity** is the cosine of the angle between two vectors, so it compares *direction*, not size: 1 means the same direction (same meaning), 0 a right angle (unrelated), -1 opposite. Real embedding scores are not absolute, so only the ranking matters.
- **The formula:** `cosine = (a · b) / (‖a‖ × ‖b‖)`. The dot product multiplies position by position and adds; the norm is the arrow's length. Dividing by both lengths removes size and keeps direction.
- **Normalization** divides a vector by its own length, so the direction is unchanged and the length becomes 1. For example `[3, 4]` has length 5 and becomes `[0.6, 0.8]`. This is not min-max scaling. With unit-length vectors the denominator is 1, so a plain dot product gives the same answer and is cheaper. R2 will check whether this model already returns normalized vectors.
- **Dependency injection in tests.** The embedder is passed in as a function, so tests use a fake and never need Ollama running.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com).

```bash
cd rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull nomic-embed-text

# Download the book into data/raw/ (the file is not committed), then record it:
python -m rag.corpus register data/raw/Algorithms-JeffE.pdf \
    --url https://jeffe.cs.illinois.edu/teaching/algorithms/book/Algorithms-JeffE.pdf --licence "CC BY 4.0"
python -m rag.corpus verify

python -m rag.probe        # how clean is the extracted text?
python -m rag.embed        # does the embedding model work?
pytest                     # 23 tests, no Ollama or real book needed
```

## 📁 Project layout

```
├── docs/RAG_Project_Plan.pdf   # the milestone plan
└── rag/
    ├── src/rag/
    │   ├── corpus.py           # records the book's source, licence and SHA-256
    │   ├── probe.py            # page and chapter counts, glyph artifacts, ligatures, repeated headers
    │   └── embed.py            # local embeddings, cosine similarity and a smoke test
    ├── tests/                  # a tiny generated PDF stands in for the book
    ├── data/raw/               # the book (ignored by Git)
    └── data/SOURCE.json        # its manifest (committed)
```

## 🧭 Principles

- **Evaluate before tuning.** A change is kept only if the numbers improve.
- **Hand-build the core** (chunking, vector search, BM25, fusion) so nothing is a black box. Production tools come in later as comparisons.
- **A citation proves nothing until it is verified.**
- **Keep the book and anything derived from it out of Git.**

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
