<div align="center">

# 📚 Algorithm Study Assistant: RAG over a textbook

**A local question-answering system over Jeff Erickson's free textbook *Algorithms*, with verified citations, built one measured step at a time.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/embeddings-Ollama%20%7C%20nomic--embed--text-black)
![NumPy](https://img.shields.io/badge/vectors-NumPy-013243?logo=numpy&logoColor=white)
![SQLite](https://img.shields.io/badge/chunk%20store-SQLite-003B57?logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/progress-R1%20of%20R12-blue)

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

The ingestion side (R0 and R1) turns the PDF into citable passages:

```
 PDF ─▶ extract ─▶ clean ─▶ structure ─▶ chunk ─▶ SQLite store
        poppler    ligatures,  chapters,    3 strategies,   chunks + metadata
        -layout    headers,    sections,    compared in R3  + content hash
                   hyphens     pages
```

## 🗺️ Progress

| # | Milestone | Status |
|---|-----------|:------:|
| R0 | Setup and corpus | ✅ |
| R1 | Extraction, cleaning and chunking | ✅ |
| R2 | Embeddings and vector search, by hand | ⏳ next |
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

**Extractor comparison** (whole book, 15 phrases checked by eye in the PDF):

| Extractor | Pages with glyph-name junk | Pages with ligatures | Words broken at line ends | Phrases found (of 15) | Time |
|---|---:|---:|---:|---:|---:|
| pypdf | 460 | 444 | 181 | 7 | 9.1 s |
| poppler (reading order) | 0 | 81 | 0 | 14 | 2.7 s |
| **poppler `-layout`** | 0 | 81 | 43 | 14 | 2.7 s |
| pymupdf | 0 | 444 | 182 | 12 | 1.1 s |

Poppler `-layout` was chosen: reading-order mode flattens the pseudo-code's indentation, splits headings from their numbers, and silently glues real compounds (`stored-program` became `storedprogram`).

**Cleaning** (136 ligatures replaced, 409 running headers removed, 443 printed page numbers captured, 136 split words rejoined, 48 real compounds kept): after cleaning, all 15 phrases are found and no ligatures or glyph names remain.

**Structure** (bookmarks, table of contents and body headings cross-checked): 128 sections (13 chapter introductions, 102 numbered sections, 13 Exercises sections), 0 unresolved problems.

**Chunking** (574 / 547 / 546 chunks; the first is the document-aware strategy):

| Strategy | Chunks | Median words | Chunks crossing a section |
|---|---:|---:|---:|
| structure (document-aware) | 574 | 307 | **0** |
| recursive (baseline) | 547 | 344 | 138 (25%) |
| fixed window (baseline) | 546 | 350 | 138 (25%) |

Exercise chunks are 219 of the 574 (38%), so R3 will test searching with and without them. Whether document-aware chunking actually retrieves better is **unproven until R3** scores all three on the same questions.

**Known leftovers.** Dotted accents come out as periods (`Hà Nô.i`, `Mātrāvr.tta`); about 3 of the 48 kept hyphens are really split words (`re-lationships`); sub-headings inside a section become the first words of the next paragraph. None is expected to matter for retrieval.

**Content note.** The book assumes stacks, queues, priority queues, balanced search trees, hash tables and amortized analysis, and does not cover them. Questions about those topics are "not covered" tests for abstention, not retrieval tests.

---

## 🧠 Milestone by milestone

Each milestone lists the **files added**, the **files changed**, the **major change**, **why** it was done, and a **Learning and concepts** block, so the project can be read in order.

### R0. Setup and corpus
- **Added:**
  - `rag/pyproject.toml`: declares the package and its dependencies (pypdf, ollama, numpy) plus the dev extras (pytest, and reportlab to build the tiny test PDF). It also tells pytest to find the code under `src/`.
  - `rag/.gitignore`: keeps the book, derived data, the virtualenv and caches out of Git, so the repo holds only code and the small manifest.
  - `rag/src/rag/corpus.py`: records which book we use. `register` writes its URL, licence, page count and SHA-256 to `data/SOURCE.json`, and `verify` fails if the file ever changes. It hashes the file in 1 MB pieces, so a large PDF never has to fit in memory.
  - `rag/src/rag/probe.py`: the first look at extraction quality, using pypdf. It counts pages and chapters, and flags glyph-name junk, ligatures, math symbols and repeated headers. It showed pypdf was unusable on 460 of 472 pages.
  - `rag/src/rag/embed.py`: wraps the local `ollama.embed` call, implements cosine similarity, and runs a smoke test that checks related sentences score higher than unrelated ones. The embedder is passed in as a function, so tests use a fake.
  - `rag/data/SOURCE.json`: the manifest `corpus.py` writes: URL, licence, download date, SHA-256, size and pages.
  - `rag/tests/`: 23 tests that use a tiny generated PDF and a fake embedder, so they never need the real book or Ollama.
  - `docs/RAG_Project_Plan.pdf`: the milestone plan this project follows.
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

### R1. Extraction, cleaning and chunking
- **Added:**
  - `rag/src/rag/extract.py`: four PDF extractors (pypdf, poppler, poppler with `-layout`, pymupdf) behind one interface: each takes the PDF path and returns one string per page. That makes them easy to score side by side and to swap.
  - `rag/src/rag/compare.py`: scores the extractors on the whole book, using damage counts (glyph names, ligatures, words broken at line ends) and 15 known phrases checked by eye. Poppler `-layout` won.
  - `rag/src/rag/clean.py`: turns raw page text into clean pages. It splits off the running header and the printed page number, replaces ligatures, normalizes accents, rejoins words hyphenated at line ends (only when the joined word occurs elsewhere in the book), and removes the left margin.
  - `rag/src/rag/structure.py`: rebuilds the book's chapters and sections from three sources that cross-check each other (bookmarks, table of contents, body headings). Anything it cannot place is reported as a problem instead of guessed.
  - `rag/src/rag/chunk.py`: cuts the book into passages with three strategies that produce the same chunk type. The document-aware one works one section at a time, keeps pseudo-code with the paragraph that introduces it, holds footnotes back, and splits exercises at problem numbers. Recursive and fixed-window baselines are there for R3 to compare. Every chunk carries chapter, section, kind and printed pages.
  - `rag/src/rag/store.py`: the SQLite chunk store. Each chunk has a content hash, and `sync_chunks` applies only the difference (add, update, remove) in one transaction, which makes ingestion idempotent.
  - `rag/src/rag/ingest.py`: runs the whole pipeline (verify, extract, clean, structure, chunk, sync). It is safe to re-run, and `--strategy all` builds all three chunk sets.
  - `rag/src/rag/show.py`: an inspector for the store. It shows counts, and lets you look at one chunk by id, a whole section, random samples, or a phrase search.
  - `rag/tests/`: new tests for extract, clean, structure, chunk and store (111 tests in total, all on tiny generated books).
- **Changed:**
  - `rag/src/rag/probe.py`: the glyph-name pattern now only matches names with a font-variant suffix (such as `oldstyle` or `c2sc`). The old pattern counted URL paths like `/creativecommons.org` as extraction damage, a bug found by running it on the real book. `rag/tests/test_probe.py` gained a test for it.
  - `rag/pyproject.toml`: added an optional `compare` extra that installs pymupdf, used only to benchmark a third extractor.
- **Major change:** the PDF becomes 574 citable chunks in a SQLite store, each with chapter, section, kind and printed pages, and ingestion is idempotent.
- **Why:** retrieval can only find what the chunks contain and can only cite what their metadata says. Poor text, wrong boundaries or missing page numbers cap every later score, so this is built and checked before any search exists.

**Learning and concepts**
- **The extractor is a design choice, not a detail.** Four extractors differed enormously on the same PDF (7 to 14 of 15 known phrases found). Choosing by measured damage counts and a list of phrases verified by eye is a small version of eval-driven development.
- **Layout mode keeps meaning that reading-order mode destroys:** indentation in pseudo-code, headings next to their numbers, and the difference between a split word and a real compound.
- **Unicode normalization.** Ligatures (`ﬁ`) are one character, so a search for `first` misses `ﬁrst`. NFC composes accents; NFKC is too aggressive here (it would turn the advanced-section marker `ª` into the letter `a`), so we use NFC plus an explicit ligature map.
- **Headers versus headings.** Running headers (`3.5. Warning: Greed is Stupid`, with a period after the number) look like section headings (`3.5    Warning: Greed is Stupid`). Mistaking one for the other would corrupt the structure. The period is the only difference.
- **Printed page versus PDF page.** PDF page 44 is printed page 26. Citations must use the number a reader sees in the book, so both are kept.
- **Heuristics need a second source to check them.** Section structure comes from three places that cross-check: bookmarks (chapters), the table of contents (which sections exist and their pages), and body headings (the exact line each starts on). A heading is accepted only if its number and title match the table of contents, which caught a heading with unusual spacing.
- **Hyphenation is ambiguous.** A hyphen at a line end is either a split word (`recur-sion`) or a real compound (`stored-program`). We join only when the joined word occurs elsewhere in the book, or the left piece is not a word anywhere.
- **Chunking decides what the retriever can find.** Too small and a passage loses its context; too large and several topics blur into one vector. There is no universal best size, so it is tuned against an eval.
- **Chunking methods:** fixed-size (cuts anywhere), recursive (tries paragraph, then line, then space breaks; the common default, often good enough), format-aware (uses the format's own structure), document-aware (adds knowledge of one specific document), semantic (cuts where sentence similarity drops) and LLM-assisted (a model picks boundaries or writes context lines). **Overlap** repeats a little text between neighbours so an idea that straddles a boundary survives whole in one chunk.
- **This project uses document-aware chunking** because the book has bookmarks, numbered headings and distinct pseudo-code. It is like a partition key: related text lives in one partition, and a chunk never crosses a section. The recursive and fixed strategies are built as baselines, and R3 measures what structure is worth.
- **Units that must stay together:** pseudo-code with the paragraph that introduces it, a figure caption with its figure, a heading with the text after it, and an exercise with its parts. Over-splitting text is harmless; cutting inside code is not.
- **Footnotes break sentences.** A footnote sits at the bottom of a page and interrupts a paragraph that continues on the next page. They are held back and placed after the finished paragraph.
- **Breadcrumbs.** A header like `Dynamic Programming > 3.7 Edit Distance` can be prepended to a chunk's text before embedding so an ambiguous chunk carries its context. The stored text and citation stay plain. Whether this helps is an R3 experiment.
- **Idempotent ingestion.** Each chunk stores a hash of its text and citation fields. Re-running compares hashes and applies only the difference, in one transaction. A second run reports 574 unchanged, and editing one chunk updates exactly that chunk. R2 will key vectors by the same hash so only changed chunks are embedded again.
- **Locality of edits.** Chunk ids are positional (`3.7-002`), but because chunking works one section at a time, an edit can renumber chunks only inside its own section.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) and Poppler (`brew install poppler`, which provides `pdftotext`).

```bash
cd rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                # add ,compare to benchmark pymupdf too
ollama pull nomic-embed-text

# Download the book into data/raw/ (the file is not committed), then record it:
python -m rag.corpus register data/raw/Algorithms-JeffE.pdf \
    --url https://jeffe.cs.illinois.edu/teaching/algorithms/book/Algorithms-JeffE.pdf --licence "CC BY 4.0"
python -m rag.corpus verify

python -m rag.probe                    # how clean is the pypdf text? (the R0 probe)
python -m rag.compare                  # score the four extractors
python -m rag.clean --show 44 125      # before and after cleaning for those PDF pages
python -m rag.structure                # chapters, sections, pages and validation problems
python -m rag.chunk --section 3.7      # print the chunks of one section
python -m rag.ingest --strategy all    # build all three chunk sets into data/derived/chunks.sqlite
python -m rag.show --random 5          # read stored chunks; also --id, --section, --grep
python -m rag.embed                    # does the embedding model work?
pytest                                 # 111 tests, no Ollama or real book needed
```

## 📁 Project layout

```
├── docs/RAG_Project_Plan.pdf   # the milestone plan
└── rag/
    ├── src/rag/
    │   ├── corpus.py           # records the book's source, licence and SHA-256
    │   ├── probe.py            # page and chapter counts, glyph artifacts, ligatures, repeated headers
    │   ├── extract.py          # four PDF extractors behind one interface
    │   ├── compare.py          # scores the extractors on damage counts and known phrases
    │   ├── clean.py            # ligatures, accents, headers, printed page numbers, margins, hyphens
    │   ├── structure.py        # chapters and sections from bookmarks, table of contents and headings
    │   ├── chunk.py            # document-aware, recursive and fixed-window chunkers
    │   ├── store.py            # SQLite chunk store with content hashes and idempotent sync
    │   ├── ingest.py           # the whole pipeline, safe to re-run
    │   ├── show.py             # inspector for the stored chunks
    │   └── embed.py            # local embeddings, cosine similarity and a smoke test
    ├── tests/                  # tiny generated books stand in for the real one
    ├── data/raw/               # the book (ignored by Git)
    ├── data/derived/           # the chunk store (ignored by Git)
    └── data/SOURCE.json        # the book's manifest (committed)
```

## 🧭 Principles

- **Evaluate before tuning.** A change is kept only if the numbers improve.
- **Hand-build the core** (chunking, vector search, BM25, fusion) so nothing is a black box. Production tools come in later as comparisons.
- **A citation proves nothing until it is verified.**
- **Keep the book and anything derived from it out of Git.**

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
