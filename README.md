<div align="center">

# 📚 Algorithm Study Assistant: RAG over a textbook

**A local question-answering system over Jeff Erickson's free textbook *Algorithms*, with verified citations, built one measured step at a time.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/embeddings-Ollama%20%7C%20nomic--embed--text-black)
![NumPy](https://img.shields.io/badge/vectors-NumPy-013243?logo=numpy&logoColor=white)
![SQLite](https://img.shields.io/badge/chunk%20store-SQLite-003B57?logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/progress-R11%20of%20R12-blue)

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

A language model already knows a lot about algorithms, so a correct answer alone does not show that retrieval worked. The project therefore checks grounding with **verified citations** and **counterfactual edits** to a copy of the book. (A closed-book baseline was planned and skipped on purpose, because the book is public and the model has very likely seen it; see R3.)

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
| R2 | Embeddings and vector search, by hand | ✅ |
| R3 | Retrieval evaluation and closed-book baseline | ✅ (closed-book skipped on purpose) |
| R4 | Tracing | ✅ |
| R5 | BM25, hybrid search and reranking | ✅ |
| R6 | Answers with verified citations | ✅ |
| R7 | Retrieval as an MCP tool | ⏳ |
| R8 | Agentic RAG: grading and rewriting | ✅ |
| R9 | Caching | ✅ |
| R10 | Injection test on retrieved text | ✅ |
| R11 | OpenSearch comparison | ✅ |
| R12 | Gradio demo (optional) | ⏳ next |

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

Exercise chunks are 219 of the 574 (38%), and R3 tested searching with and without them (leaving them out helped). R3 also scored all three strategies on the same questions: the document-aware one is not worse, and is kept for its citations (see below).

**Known leftovers.** Dotted accents come out as periods (`Hà Nô.i`; the title `Mātrāvr.tta` is now corrected by hand); about 3 of the 48 kept hyphens are really split words (`re-lationships`); sub-headings inside a section become the first words of the next paragraph. None is expected to matter for retrieval.

**Embeddings** (`nomic-embed-text`, 768 dimensions): 4,998 vectors are stored (3 chunk strategies × 3 text variants; identical texts share one vector). The model already returns unit-length vectors: their lengths range from 0.9999992 to 1.0000008. R3 scored them (next block).

**Retrieval evaluation** (R3: 64 questions, 58 answerable and 6 not covered; a hit is a chunk from a gold section;
18 indexes = 3 chunk strategies × 3 text variants × exercises in or out). The best rows, by MRR:

| Index | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| structure / prefix+breadcrumb / exercises out | 0.79 | 0.90 | 0.95 | 0.841 |
| fixed / prefix+breadcrumb / exercises out | 0.79 | 0.88 | 0.95 | 0.840 |
| structure / plain / exercises out | 0.78 | 0.93 | 0.97 | 0.834 |
| recursive / prefix+breadcrumb / exercises out | 0.78 | 0.91 | 0.93 | 0.831 |
| fixed / plain / exercises **in** (the weakest) | 0.60 | 0.88 | 0.90 | 0.716 |

- **Leaving out the Exercises chunks helps in all 9 matched pairs** (MRR +0.026 to +0.064). It is the one effect that never flips.
- **The breadcrumb helps the strategies that cross sections** (recursive 0.787 to 0.831, fixed 0.781 to 0.840 with exercises out) and barely moves the structure strategy (0.834 to 0.841), whose chunks already stay inside one section.
- **The task prefix has no clear effect** (structure falls 0.834 to 0.819, the other two rise).
- **The top rows are tied** (within 0.01 MRR; one question is worth about 1.7 points), so retrieval scores alone do not prove structure-aware chunking wins. It is kept for its citations: its chunks never cross a section.
- **Where retrieval fails: the vocabulary gap.** Exact terms and definitions are near-perfect, but paraphrases that avoid the book's words miss: "order tasks when some must wait for others" never reaches 6.3 (Topological Sort) and ranks scheduling chunks instead. BM25 will not fix this (no shared words); reranking (R5) and query rewriting (R8) are aimed at it.
- **A score threshold cannot separate "covered" from "not covered".** Best-score ranges overlap (covered 0.56 to 0.88, not covered 0.54 to 0.71), because the book uses heaps and search trees constantly without explaining them. Abstention needs the model to judge the passages (R6).

**Grounded answers** (`llama3.1:8b`, default setup: structure chunks, plain text, top 5 passages; 64 questions, scored by code with no judge model):

| Case | Result |
|---|---|
| Not-covered questions that abstained | 5 of 6 (83%) |
| Answerable questions that wrongly abstained | 4 of 58 |
| Gold section retrieved (54 questions): answer cited a gold section | 48 of 54 (89%), and 3 abstained |
| Gold section missed (4 questions): confident answer anyway ("grounded but wrong") | 3 of 4 |
| Citations | 55 answers, 1 without a citation, 0 with an invalid citation number |

A closed-book baseline was deliberately not scored. The book is public, so the model has very likely seen it in training, and a closed-book score would mostly measure memorization instead of telling us what retrieval adds. The counterfactual edits in R6 are the better test of whether answers come from the book. Whether the cited passage really supports the claim is not checked until R6.

**Tracing** (15 traced requests recorded by the grounded-answer eval, `python -m rag.traces --stats`):

| Step | Runs | p50 | p95 | max |
|---|---:|---:|---:|---:|
| embed_query | 15 | 16.4 ms | 499.3 ms | 499.3 ms |
| retrieve | 15 | 0.4 ms | 0.7 ms | 0.7 ms |
| build_prompt | 15 | 0.0 ms | 0.1 ms | 0.1 ms |
| **generate** | 15 | **6,849 ms** | 12,789 ms | 12,789 ms |
| verify | 15 | 0.0 ms | 0.2 ms | 0.2 ms |

Prompts used 34,287 tokens in total against 1,324 generated (about 2,290 in and 88 out per request). **Generation is essentially all of the time**: the typical request spends about 6.8 s in the model and under 1 ms searching the book. The slow `embed_query` tail (about 0.5 s) is most likely the embedding model loading on its first call, which I have not confirmed. This is a small sample, so read it as a first look, not a benchmark.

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
- **Normalization** divides a vector by its own length, so the direction is unchanged and the length becomes 1. For example `[3, 4]` has length 5 and becomes `[0.6, 0.8]`. This is not min-max scaling. With unit-length vectors the denominator is 1, so a plain dot product gives the same answer and is cheaper. R2 checked this: yes, this model already returns unit-length vectors.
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
  - `rag/src/rag/chunk.py`: `is_diagram_line` now also recognizes the rows of a drawn matrix (a line of at least 8 tokens where 70% or more are a bare `0` or `1`) as diagram debris, so rows like `d   0 0 1 0 0 0 1 0 ...` no longer end up as chunk text. Ordinary sentences that happen to contain a few 0s and 1s are kept.
  - `rag/src/rag/structure.py`: a small `TITLE_FIXES` table and `fix_title` correct a section title whose accent the PDF extracts as a stray period (`Mātrāvr.tta` becomes `Mātrāvṛtta`). It is set by hand because no rule can tell which period is an accent.
  - `rag/tests/test_chunk.py`, `rag/tests/test_structure.py`: one test each for the two fixes (134 tests in total).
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
- **Read real chunks, then fix what you find.** Reading stored chunks with `show.py` turned up leftovers the counts could not see: matrix rows in the text and a garbled title. A pattern fits the first (a line that is mostly bare `0`/`1` tokens is debris) and a hand table fits the second (one title, no rule can tell which period is an accent). Each fix has a test that also checks a normal sentence is *not* removed, so a debris filter cannot start eating real text. After changing chunking, re-run `rag.ingest` and `rag.vectors` so the stored chunks and vectors match the new text.

### R2. Embeddings and vector search, by hand
- **Added:**
  - `rag/src/rag/vectors.py`: the indexing and search core. `embed_chunks` embeds every chunk once and stores the vector in SQLite under a hash of the model plus the exact text sent, so a re-run embeds only what changed. `VectorIndex` loads one strategy's vectors into a single matrix and finds the top-k by cosine similarity with one matrix multiply. It also defines the three text variants (`plain`, `prefix`, `prefix+breadcrumb`) that R3 will score.
  - `rag/src/rag/search.py`: a command-line search. It embeds a question the same way the chunks were embedded and prints the top results with score, citation, breadcrumb and a snippet. Options pick the strategy and variant, and `--no-exercises` skips the exercise chunks.
  - `rag/tests/test_vectors.py`: 21 tests with a fake embedder, covering variants, hashing, normalization, re-run behaviour, ranking, filtering and error cases (132 tests in total).
- **Changed:**
  - `rag/src/rag/embed.py`: `ollama_embed` now passes `truncate=False`, so a text longer than the model's context window raises an error. Before, Ollama would silently embed only the start of it, which would index a long, code-heavy chunk incompletely and nobody would notice.
- **Major change:** every chunk now has a stored vector, and a question can be answered with the top-k most similar passages and their citations, using search written by hand.
- **Why:** retrieval is the heart of RAG, and building it by hand shows exactly what a vector database does. The three text variants are built now so R3 can measure which one retrieves best instead of guessing.

**Learning and concepts**
- **A vector depends on the model and the exact text.** The same chunk with a different prefix or breadcrumb is a different vector. So vectors are keyed by a hash of (model, exact text embedded), not by the chunk id. Re-runs embed only what changed, identical texts are embedded once, and changing the model or a variant never reuses a wrong vector.
- **Task prefixes.** `nomic-embed-text` was trained with `search_document: ` before passages and `search_query: ` before questions. Ollama does not add them, so we do. A query and a passage must be embedded by the same model, and whether the prefix helps is an R3 measurement.
- **Unit vectors turn cosine into a dot product.** If every vector has length 1, the cosine formula's denominator is 1, so similarity is just `a · b`. Searching all chunks is then a single `matrix @ query`.
- **The model already normalizes.** R0 left this open. The stored vectors show it: the lengths the model returned range from 0.9999992 to 1.0000008, so they are already unit length. We normalize anyway as a safeguard (another model might not), and a zero vector is guarded against division by zero.
- **Exact vs approximate nearest-neighbour search.** Our search compares the question with every chunk, which is exact. With 574 chunks of 768 numbers (about 1.8 MB) it is instant. Approximate methods (such as HNSW graphs) skip most comparisons and trade a little accuracy for speed, which only matters at millions of vectors.
- **Top-k without a full sort.** `argpartition` finds the k best scores without sorting everything, then only those k are sorted.
- **Filtering before ranking.** Excluded kinds (such as exercises, 38% of the chunks) get a score of minus infinity, so they never appear and the result still has up to k items.
- **Scores are not absolute.** A related pair scored 0.81 and an unrelated pair 0.39 in R0, so only the ranking is meaningful, never a fixed threshold.
- **Embeddings match meaning, not exact terms.** That is their strength and their weakness: a search for an algorithm's name may rank by topic. R5 adds BM25 for exact terms.
- **Never fail silently.** Truncation is switched off so over-long text is an error. A question embedded by a different model is rejected by its dimension. Searching before embedding says which command to run.
- **A database is enough as a vector store here.** Vectors are stored as float32 bytes in SQLite next to the chunks, with the dimension and the model's own vector length recorded for checking.

### R3. Retrieval evaluation and closed-book baseline
- **Added:**
  - `rag/eval/questions.jsonl`: the 64 labelled questions (paraphrase 16, steps 11, multi-section 9, why 7, definition 6, not covered 6, exact term 4, runtime 3, vague 2). Each answerable question names its gold section(s) and one evidence word that must appear in them, and each not-covered question lists words that must appear nowhere in the book.
  - `rag/src/rag/evalset.py`: loads the questions and validates the labels against the book (the evidence word is really in a gold section, the "absent" words are really absent), so a wrong label cannot quietly distort the scores.
  - `rag/src/rag/evaluate.py`: scores retrieval for 18 indexes (3 chunk strategies × 3 text variants × exercises in or out) with recall@k and MRR. A chunk is a hit when the section it starts in, or any section it overlaps, is a gold section, which is fair to the baselines. For not-covered questions it records the best score. `--save` writes the numbers to `eval/results/r3.json`.
  - `rag/src/rag/generate.py`: two ways to answer the same question. Grounded puts the top passages in the prompt as `[1]`, `[2]`, and requires the answer to cite them and say NOT COVERED when they do not answer. Closed-book sends no passages at all. The chat model is passed in as a function (a real one runs at temperature 0), so tests use a fake.
  - `rag/src/rag/answer_eval.py`: scores grounded answers using only what code can check: did it abstain, how many passages it cited and whether any cited number was never in the prompt, whether retrieval put a gold section in the prompt, and whether a cited passage is from a gold section. Answer text stays in `data/derived/` (ignored by Git).
  - `rag/src/rag/ask.py`: ask the book a question from the command line, with `--closed-book` to skip retrieval and `--show-prompt` to print exactly what the model is sent.
  - `rag/tests/test_evalset.py`, `test_evaluate.py`, `test_generate.py`, `test_answer_eval.py`: 22 new tests (156 in total), all on fake models and tiny data.
  - `rag/eval/results/r3.json`, `answers.json`: the saved scores. They hold numbers and question ids only, no book text.
- **Changed:** no existing code. The evaluation reuses the vectors and search from R2 as they were.
- **Major change:** retrieval now has a score. 18 index setups were compared on the same 64 questions, and a first grounded-answer pass shows how the model behaves when it is given passages.
- **Why:** every later change (BM25, hybrid, reranking, verified citations) is only worth keeping if a number improves, so the measuring stick has to exist first. Retrieval is measured separately from generation so a bad answer can be traced to the step that caused it.

**Learning and concepts**
- **Measure retrieval separately from generation.** If an answer is wrong, you need to know whether the right passage was never found (a retrieval failure) or was found and misused (a generation failure). Recall and MRR look only at what was retrieved.
- **Gold labels.** Each question is labelled with the section(s) that answer it, made by hand and then validated against the book. A label error lowers every score without anyone noticing, so the labels are checked by code.
- **recall@k** is the share of questions where a gold chunk appears in the top k. **MRR** (mean reciprocal rank) averages 1/rank of the first gold chunk (rank 1 gives 1, rank 4 gives 0.25, not found gives 0), so it rewards putting the right passage first. With 58 answerable questions one question is worth about 1.7 points.
- **A fair hit rule.** The baselines cut across sections, so a chunk counts if it starts in or overlaps a gold section. Without that, the baselines would be penalized for the way they chunk instead of for what they contain.
- **Compare in matched pairs.** Changing one thing while holding the rest fixed isolates its effect. That is how leaving out the exercises showed up as helpful in all 9 pairs, while the task prefix had no consistent effect.
- **Do not over-read small differences.** The top rows differ by under 0.01 MRR, which is less than one question. The scores do not prove structure-aware chunking is better, only that it is not worse. It is kept for its citations.
- **Question types matter.** Exact terms and definitions are near-perfect, while paraphrases that avoid the book's words fail. This is the **vocabulary gap**: embeddings match meaning, but a question like "order tasks when some must wait for others" never reaches Topological Sort. Plain keyword search cannot fix it (no shared words), which is why reranking (R5) and query rewriting (R8) are planned.
- **Scores cannot decide "covered or not".** Best-score ranges overlap (covered 0.56 to 0.88, not covered 0.54 to 0.71), so a threshold fails. Abstaining needs the model to read the passages and judge them.
- **Grounded but wrong.** When retrieval misses the right section, the model may still answer confidently from the wrong passages and cite them. Checking only that a citation exists would miss this, which is why R6 verifies that the cited text supports the claim.
- **Check what code can check.** Citation numbers that were never in the prompt, an answer with no citation, and abstention are all checkable without a judge model. A cited gold section is only a proxy for a correct answer, and the README says so.
- **Why the closed-book baseline was skipped.** A closed-book run (the same questions with no passages) is meant to show how much a model already knows, so retrieval is credited only for what it adds. That only works when the book was not in the model's training data. This book is free and public, so the model has very likely seen it: a high closed-book score would mean memorization, not that retrieval is unnecessary, and a low one would not prove the opposite. This is **training-data contamination**. The better proof that answers come from the retrieved text is R6's **counterfactual edits**: change a fact in a copy of the book and check the answer follows the edit. The closed-book mode still exists in `generate.py` and `ask.py` as a way to look at what the model says unaided.
- **Dependency injection again.** The chat model is a function argument, so tests run with a fake and never need Ollama. Temperature 0 keeps runs repeatable.
- **Keep the book out of Git.** Saved results contain scores and ids only, and answer text is written to an ignored folder.

### R4. Tracing
- **Added:**
  - `rag/src/rag/tracing.py`: a small tracer that records what happened inside one request as structured data. `with tracer.trace(...)` wraps a request and `with tracer.span("retrieve")` wraps a timed step inside it, with named facts attached (chunk ids, scores, token counts). When the request ends, one JSON line is appended to `data/derived/traces.jsonl`. An error inside a span is recorded and then raised again, a span outside a trace is an error, and a `NULL_TRACER` with the same interface does nothing, so code never has to ask whether tracing is on.
  - `rag/src/rag/pipeline.py`: the online path in one place, as five traced steps: `embed_query`, `retrieve`, `build_prompt`, `generate`, `verify`. `answer_question` answers from the book and `answer_without_book` answers closed-book. The command line and the evaluation both call it, so they leave the same kind of trace.
  - `rag/src/rag/traces.py`: the viewer. It lists recent requests, shows one as a tree (the id can be shortened), adds the exact prompt and raw answer with `--full`, finds every trace for an eval question, searches by text, lists the slowest, and prints time per step (p50, p95, max) and token totals with `--stats`.
  - `rag/tests/test_tracing.py`, `test_pipeline.py`, `test_traces.py`: 18 new tests (174 in total), covering the JSON line, nesting, errors, the five steps in order, abstention, and the viewer's statistics.
- **Changed:**
  - `rag/src/rag/generate.py`: new `OllamaChat` class. It works like the old chat function but keeps what the last call cost (model, prompt tokens, output tokens, total and load time) in `last_stats`, so the trace can record it without changing the chat function's signature.
  - `rag/src/rag/ask.py`: now answers through the pipeline. New `--no-trace` and `--traces` options, and it prints the trace id and the command to replay it.
  - `rag/src/rag/answer_eval.py`: each of the 64 questions now goes through the pipeline, so every one leaves a trace tagged with its question id, type, strategy and model. Same `--no-trace` and `--traces` options.
- **Major change:** every question, from the command line or the eval, now leaves a replayable record of the exact prompt, the chunks retrieved with their scores, the answer, the citations, the time of each step and the token counts.
- **Why:** when an answer is wrong you need to see what the model was actually given. Without a trace you can only guess whether retrieval failed (the right passage was never in the prompt) or generation failed (it was there and misused). The same record shows where the time goes, which R9 (caching) will need.

**Learning and concepts**
- **Trace, span, attribute.** A trace is everything that happened for one request, a span is one timed step inside it (spans can nest), and an attribute is a named fact on a span. This is the vocabulary used by OpenTelemetry, Langfuse, LangSmith and Phoenix, so what is built here transfers to those tools.
- **Replay a bad answer after the fact.** The trace holds the exact prompt, so you can read what the model saw instead of re-running and hoping. That separates a retrieval failure from a generation failure, which is the first question to ask about any wrong answer.
- **Structured data, not log lines.** One JSON object per request, appended to a file (JSON Lines), can be searched, counted and read by a script. A printed sentence cannot.
- **The null object pattern.** `NULL_TRACER` has the same interface and does nothing, so instrumented code never needs an "if tracing" check, and untraced use (tests, quick calls) costs nothing.
- **Fail loudly.** An error in a step is recorded in the trace and then raised again, so tracing never hides a failure. A span outside a trace is an error instead of a silent loss, and traces do not nest, because one request is one trace.
- **One path for every entry point.** The command line and the eval call the same pipeline, so what is measured is what is shipped, and their traces look the same.
- **Capture cost with the answer.** Ollama reports token counts and durations in nanoseconds, which are converted to milliseconds and stored next to the answer. `OllamaChat` remembers the last call's numbers, a side channel that leaves the chat function's signature alone.
- **Percentiles beat averages.** p50 is the typical request, p95 is the slow end that users notice, and max is the worst. An average would hide a slow tail.
- **Privacy by location.** Traces contain the exact prompt and answer, which include book text, so they live in `data/derived/` and stay out of Git.
- **What the first traces showed.** Generation is almost all the latency (see the findings), so speeding up retrieval would change little, and long prompts are the cost to watch.

### R5. BM25, hybrid search and reranking
- **Added:**
  - `rag/src/rag/bm25.py`: keyword search written by hand, with no library. A passage scores higher for each question word it contains, with three adjustments: rare words count more (IDF), repeats count less and less (saturation), and a match in a short passage beats the same match in a long one (length). It has an `--explain` option that shows which words produced a score.
  - `rag/src/rag/hybrid.py`: runs vector search and BM25 side by side and merges the two rankings with reciprocal rank fusion (RRF). It merges by rank, not by score, because a cosine (about 0.5 to 0.9) and a BM25 score (0 to 20 or more) are not on the same scale.
  - `rag/src/rag/rerank.py`: a second stage. A cross-encoder model (`ms-marco-MiniLM-L-6-v2`, run locally) reads the question and each candidate passage together and scores how well it answers. It reorders the first stage's top 20 and keeps the top 5. Scores are cached per (question, passage), and the trace records what moved.
  - `rag/src/rag/setups.py` and `rag/eval/setups.json`: every pipeline is now a named setup (retriever, chunking, text variant, k, pool, reranker, answering model), and only the fields that differ from the defaults are written. A misspelt field is rejected instead of silently ignored. The file is committed, so each result can be traced to a reviewable definition.
  - `rag/src/rag/retrieval.py`: turns a setup into a working retriever. `evaluate`, `ask` and `answer_eval` all build their pipeline here, so what is measured is what is asked.
  - `rag/tests/test_bm25.py`, `test_hybrid.py`, `test_rerank.py`, `test_retrieval.py`, `test_setups.py`: new tests (54 new or changed, 228 in total), on fake models and tiny data. They check the BM25 formula, the RRF scores, that a reranker can promote a low-ranked passage but never one outside the pool, and that every kind of setup builds.
- **Changed:**
  - `rag/src/rag/evaluate.py`: now scores named setups side by side (`python -m rag.evaluate vector rerank`) instead of the fixed 18-index grid. `--misses NAME` lists the questions a setup misses in its top 5, and `--save` writes numbers only to `eval/results/retrieval-<names>.json`.
  - `rag/src/rag/ask.py` and `rag/src/rag/answer_eval.py`: take `--setup NAME` instead of separate flags for chunking, text variant, k and models, so the CLI and the evaluation run the same pipeline. The answer files are now named per setup.
  - `rag/src/rag/pipeline.py`: takes a retriever, so `embed_query` is now a step inside `retrieve`, and a reranked request also shows `first_stage` and `rerank` steps. Each trace carries its full setup.
  - `rag/src/rag/traces.py`: the viewer shows the new attributes (retrieval method, pool, candidates, and where each reranked passage stood before).
  - `rag/pyproject.toml`: new optional `rerank` extra (`sentence-transformers`, which pulls in PyTorch), so the base install stays light.
- **Major change:** retrieval is now a choice of named setups that can be compared on the same 64 questions: vectors, BM25, hybrid, and a reranker on top of vectors or hybrid.
- **Why:** R3 showed vectors failing on some questions and R4 made failures visible. R5 tests the standard fixes with numbers instead of assuming they help. Hybrid search and reranking are widely recommended, and on this book only one of them paid off.

**Result** (58 answerable questions, top 5 chunks, exercises excluded; `python -m rag.evaluate`):

| Setup | R@1 | R@5 | R@10 | MRR | Separation |
|---|---:|---:|---:|---:|---:|
| vector (baseline) | 0.79 | 0.93 | 0.97 | 0.845 | 0.90 |
| bm25 | 0.59 | 0.84 | 0.86 | 0.683 | 0.77 |
| hybrid (vector + BM25, RRF) | 0.72 | 0.90 | 0.97 | 0.802 | 0.72 |
| **rerank** (top 20 vectors, cross-encoder) | 0.76 | **0.98** | 0.98 | 0.836 | 0.81 |
| rerank-hybrid | 0.74 | 0.91 | 0.98 | 0.820 | 0.81 |

- **Reranking is the one that helped.** It cut top-5 misses from 4 questions to 1 (`q51`), fixed three that vectors missed (`q18`, `q37`, `q45`) and broke none. It did not improve the first place: R@1 and MRR are slightly below plain vectors.
- **Hybrid search did not help here.** It fixed one question (`q45`) but pushed out three that vectors had right (`q46`, `q52`, `q54`). BM25 alone is much weaker than vectors, and it found only one passage (`q18`) that vectors missed, so fusing the two diluted a good ranking.
- **Reranking also made "is this covered?" harder to tell.** Separation, which measures how well the best score tells covered questions from uncovered ones, dropped from 0.90 to 0.81. Cross-encoder scores are only meaningful for ordering within one question, so a threshold on them cannot decide whether to abstain.
- **Small sample.** With 58 questions, one question is worth about 1.7 points of recall, so differences of a point or two between setups are noise. The reranker's three fixed questions are the part to trust.
- The default setup in `eval/setups.json` is now `rerank`.

**Learning and concepts**
- **BM25 is counting, not a model.** Score = sum over question words of rarity × saturated frequency × length adjustment. It needs no training and no embeddings, and it is the same formula Lucene, Elasticsearch and OpenSearch use, which R11 will compare against.
- **Lexical and semantic search fail in different ways.** BM25 needs the same words, vectors need similar meaning, and an exact term such as "Bellman-Ford" suits BM25. In this book, though, exact terms were already near-perfect for vectors, so BM25 added almost nothing.
- **Fuse by rank, not by score.** Scores from different retrievers are on different scales, so reciprocal rank fusion adds `1 / (k + rank)` instead. A passage both lists like rises, and neither list can veto the other.
- **Two-stage retrieval.** A fast first stage (precomputed vectors or word counts) finds candidates, and a slower, more accurate second stage reorders only those. A bi-encoder embeds question and passage separately, so passages can be precomputed. A cross-encoder reads them together, so it can match "wait for others" to a passage about dependencies, but nothing it computes can be precomputed.
- **A reranker can only reorder what it is given.** A passage outside the top 20 can never be promoted, so the pool size sets the ceiling on what it can fix. A test locks this in.
- **Popular techniques are hypotheses.** Hybrid search is standard advice and made this book worse. Measuring on your own labelled questions is the only way to know, and a negative result is a result.
- **Retrieval metrics and answer metrics are different.** Reranking improved recall but weakened the abstention signal, so a better retriever can make another part of the system harder.
- **Name the experiment.** Putting a whole pipeline in a named, committed setup replaces a dozen flags, makes results reproducible, and lets `ask`, `evaluate` and `answer_eval` share one definition. Rejecting unknown fields stops a typo from quietly running the wrong experiment.
- **Optional heavy dependencies.** The reranker needs PyTorch, so it is an extra (`pip install -e ".[rerank]"`) and the rest of the project works without it.

### R6. Answers with verified citations
- **Added:**
  - `rag/src/rag/verify.py`: a pure-code check, with no model. In the new "evidence" answer format every claim names a passage and gives an exact quote as proof, and this module tests whether the quote really appears in that passage. Each claim ends as `verified`, `quote_not_found`, `too_short`, `garbled` (a formula scrambled by PDF extraction) or `invalid_passage`, and one failed claim fails the whole answer with the reason stated. Failed quotes also get a fuzzy "near miss" score, so we can tell an invention from a copying slip.
  - `rag/src/rag/judge.py`: a judge model (`qwen2.5:14b`) that reads one (question, claim, quote) and answers two yes/no questions: is the quote relevant to the question, and does it state the claim. Code, not the model, turns the two answers into `supported`, `not_supported` or `irrelevant`.
  - `rag/src/rag/label_sample.py`: picks 20 claims for hand labelling, written to `labels.md` (what you fill in) and a separate key file (so the question type does not bias you). Only claims whose quote passed the existence check are sampled, including some answers to questions the book does not cover.
  - `rag/src/rag/judge_eval.py`: measures how often the judge agrees with the hand labels, with a confusion matrix and each disagreement, before anyone trusts its verdicts.
  - `rag/src/rag/judge_answers.py`: judges every claim of a whole evidence run and reports how much of it is really backed. Verdicts are cached, so a stopped run resumes.
  - `rag/tests/test_verify.py`, `test_judge.py`, `test_judge_answers.py`, `test_label_sample.py`: tests with a fake judge, plus new cases in the existing test files (296 tests in total, 68 new).
- **Changed:**
  - `rag/src/rag/generate.py`: a second answer format, `evidence`. The model returns JSON claims (`claim`, `passage`, `quote`), and Ollama is given a JSON schema so the reply cannot be malformed. Code writes the `[n]` markers itself, so a model that forgets them cannot produce an uncited answer. `OllamaChat` now has a timeout and a maximum answer length, and raises `ModelTimeout` instead of waiting forever.
  - `rag/src/rag/pipeline.py`: the `verify` step runs the quote check for the evidence format and records the status of every claim in the trace.
  - `rag/src/rag/answer_eval.py`: scores verification (answers fully verified, claims verified, fabricated quotes, near misses, unreadable replies). A question whose model call times out is skipped and listed, so one stall cannot lose a long run.
  - `rag/src/rag/ask.py`: for the evidence format it prints `VERIFIED` or `NOT VERIFIED` with the reason, and each claim's status and quote.
  - `rag/src/rag/setups.py` and `rag/eval/setups.json`: new fields `answer_format`, `llm_timeout_s` and `llm_max_tokens`, and two new setups, `rerank-evidence` and `vector-evidence`.
  - `rag/src/rag/rerank.py`: the reranker is pinned to the CPU, because on Apple Silicon PyTorch and Ollama both used the GPU and could stall each other.
  - `rag/src/rag/traces.py`: shows the new verification attributes.
- **Major change:** an answer is no longer just text with `[1]` markers. Each claim carries an exact quote, code checks that the quote is in the cited passage, and a judge model (measured against hand labels) checks that the quote says what the claim says.
- **Why:** R3 showed that a citation marker proves nothing: a model can cite a passage it never used, or invent a source. A quote that code can find in the book is something a model cannot fake cheaply, and where the check fails it says why.

**Result** (`rerank` retrieval, 64 questions, `llama3.1:8b` answering):

| | Prose citations (`rerank`) | Evidence format (`rerank-evidence`) |
|---|---:|---:|
| Answerable questions wrongly abstained | 2 | 0 |
| Cited a gold section, of 57 where it was retrieved | 49 | 53 |
| Not-covered questions abstained, of 6 | 5 | 4 |
| Answers whose every quote is in its passage | not checkable | 26 of 60 |
| Claims whose quote is in its passage | not checkable | 119 of 160 |
| Answers with a quote not found in its passage | not checkable | 24 (20 claims were near misses) |

| Judge outcome for the 160 claims | Claims |
|---|---:|
| supported (quote exists and states the claim) | 72 |
| not supported (real, on topic, but does not state it) | 16 |
| irrelevant (real, but does not help answer) | 31 |
| quote not found in the passage | 41 |

- **Only 13 of 60 answers were fully backed** by the book, even though 53 of 57 cited the right section. A citation to the right place is not the same as proof, and this is the gap R6 exists to show.
- **Lots of real quotes still miss the point.** 31 claims quoted real text that did not help answer the question, and the judge flagged 3 of the 5 claims in answers to questions the book does not cover.
- **A better prompt changed the picture a lot.** The first evidence prompt gave 16 of 61 answers fully verified from 237 claims. Asking for "as few claims as needed" gave 26 of 60 from 160, and it also made the model abstain more often on questions the book does not cover.
- **The judge is only a hint.** It agreed with the hand labels on 13 of 20 items (65%; 15 of 20 with its first prompt), and its mistakes went both ways (3 too generous, 4 too strict). The labels came from Claude and Sourabh, not from experts, and 20 items is a very small test, so every judged count is approximate. `quote_not_found` is the only exact number, because code produces it.

**Learning and concepts**
- **A citation marker is not evidence.** `[2]` only says the model wants you to look at passage 2. Making it return an exact quote turns the claim into something code can test.
- **Verify what code can verify, then say what it cannot.** An exact-substring check proves the words are in the passage. It cannot prove they support the claim or answer the question, so the check is strict, deterministic and honest about its limit.
- **Strict matching, with the near miss recorded.** A fuzzy match would accept honest copying slips but also accept inventions. Strictness fails closed, and the stored similarity lets you see whether it rejects mostly slips (20 of the claims were close) before deciding to relax it.
- **Why a judge model is needed at all.** A real but irrelevant quote passes the code check, so a second layer asks whether the quote is relevant and says what the claim says. Asking about one small item at a time is what makes a model judge usable.
- **Two yes/no questions beat one three-way answer.** Splitting "relevant?" and "says the claim?" and letting code combine them removes the model's chance to blur the labels. Putting the short reason before each verdict makes it commit to a justification first.
- **Measure the judge before trusting it.** Hand-label a sample, compute agreement and a confusion matrix, and read each disagreement. 65% on 20 items means "a hint to look at", and it is the reason the results above carry caveats.
- **Do not let the grader see the answer key.** The question types and abstention flags are kept in a separate file while labelling, so the labeller is not nudged.
- **Constrained output.** Giving Ollama a JSON schema means a small model cannot return malformed JSON (0 unreadable replies in 64), so the interesting failures are about content, not format.
- **Let code write the formatting.** Citation markers are added by code from the claim's passage number, so the answer cannot be uncited by accident.
- **Every LLM call needs a timeout and a length cap.** A stalled or looping model otherwise holds up a whole evaluation. A timed-out question is skipped and listed so it can be re-run.
- **Prompt changes are experiments.** The same model gave very different verification rates under two prompts, so a result is only meaningful together with its prompt, and the earlier run (`answers-rerank-evidence-v1.json`) is kept for comparison.
- **Hardware contention is a real bug source.** Two GPU users on one laptop (PyTorch and Ollama) can stall each other, and pinning the small model to the CPU fixed it.

### R8. Agentic RAG: grading and rewriting
- **Added:**
  - `rag/src/rag/corrective.py`: a quality inspector around retrieval, with a bounded retry. After the first search a grader model reads the question and the top passages and says whether they are about the question's subject. If not, a rewriter turns the question into two short queries in the book's own vocabulary, each is searched, and all the rankings are merged with RRF and graded again. It stops after `max_retries` rewrites. Both helper calls fail open: a timeout or unreadable reply keeps the passages we have, and only an explicit "insufficient" after every retry counts as giving up. The rewriter can also be shown the book's table of contents, built from the stored chunks, so it can use real section titles.
  - `rag/tests/test_corrective.py`: 18 new tests (314 in total), with fake models. They cover grade and query parsing, no retry when the first search is good, rewriting only after a "no", the retry limit, repeated queries being dropped, timeouts failing open, and what the trace records.
- **Changed:**
  - `rag/src/rag/retrieval.py`: `build_retriever` wraps the retriever in the grade-and-retry loop when a setup has `max_retries` above 0. The wrapper has the same `retrieve` call, so nothing downstream changes.
  - `rag/src/rag/setups.py` and `rag/eval/setups.json`: new fields `max_retries`, `rewrite_with_contents` and `abstain_when_unsure`, and three new setups, `rerank-retry`, `rerank-retry-abstain` and `rerank-retry-toc`.
  - `rag/src/rag/pipeline.py`: reads what the retry loop did. If the grader gave up and the setup says `abstain_when_unsure`, the answer is NOT COVERED and the answering model is never called. Otherwise the model still gets the passages.
  - `rag/src/rag/generate.py`: `Answer` records how many rewrites were needed and whether the grader gave up.
  - `rag/src/rag/answer_eval.py`: reports how many questions needed a rewrite, how many then had a gold section, and whether the grader's "no" was right (not covered) or wrong (answerable). `rag/src/rag/ask.py` says when a rewrite happened or the grader was not satisfied, and `rag/src/rag/traces.py` shows the new `grade` and `rewrite` attributes.
- **Major change:** retrieval can now judge its own results and try again, instead of always handing the answering model whatever the first search returned.
- **Why:** vector search and reranking cannot bridge a vocabulary gap, such as "tasks must wait for others" versus the book's "topological sort" (see R3). A model that knows the book's vocabulary can write the query the book would answer. Grading before any answer is written means a bad search costs one cheap call, not a wrong answer.

**Result** (`rerank` retrieval, 64 questions, `llama3.1:8b` for answering, grading and rewriting):

| | `rerank` (no retry) | `rerank-retry` (final grader) | First, strict grader, abstaining |
|---|---:|---:|---:|
| Questions the grader sent back for a rewrite | 0 | 8 | 21 |
| Answerable questions with a gold section retrieved, of 58 | 57 | **58** | 58 |
| Cited a gold section | 49 | 50 | 43 |
| Answerable questions wrongly abstained | 2 | 2 | **9** |
| Not-covered questions abstained, of 6 | 5 | 5 | 5 |
| Grader said no after every retry | n/a | 6 (4 not covered, 2 answerable) | 14 (5 not covered, 9 answerable) |

- **Rewriting fixed the one retrieval miss.** All 4 answerable questions that needed a rewrite then had their gold section in the top 5, and the one confidently wrong answer from missed retrieval is gone. The gain is small, one more cited gold section out of 58, because reranking had already left little to fix.
- **The first grader was too strict, and a strict grader is worse than none.** It sent 21 questions back and, because the answer step said NOT COVERED whenever it still said no, it lost 7 answerable questions and gained no uncovered ones (cited gold 49 down to 43). I rewrote its prompt to "when unsure, answer true", which cut the retries to 8, and made abstaining a separate switch (`abstain_when_unsure`) that is off by default.
- **The final grader's "no" is a decent signal, though it is unused.** It said no on 4 of the 6 uncovered questions and 2 of 58 answerable ones. I did not run a version that abstains on it, so I cannot say yet whether using it would help.
- **`rerank-retry-toc` has no saved result yet.** The setup exists, but I have not scored it.
- **Cost.** A question that is retried costs a grade, a rewrite, up to four extra searches and another grade. In this run that was 14 rewrite rounds for 8 questions, and questions that were already fine cost only one grading call.

**Learning and concepts**
- **Agentic RAG is a loop with a stopping rule.** Retrieve, grade, and if the grade is bad rewrite and retrieve again, with a hard cap on the retries so the pipeline always ends. This is corrective RAG: checking the passages before anything is written.
- **Grade the evidence, not the answer.** Grading before generation is cheap and catches a bad search early. The grader only decides whether the right material is present, because the answer step is the one that writes and cites.
- **Fail open on a helper's failure, fail closed on an explicit verdict.** A timeout or garbled reply is not a "no", so it keeps the passages (`sufficient` is `None`, not `False`). Only a clear "insufficient" after every retry counts, and in that case the code decides, not the model.
- **A three-valued result.** Yes, no and "could not tell" are different, and treating "could not tell" as "no" would turn every glitch into an abstention.
- **Query rewriting bridges the vocabulary gap.** The rewriter writes queries in the book's terms, and each one is searched. The rankings are merged with the same RRF as hybrid search, and a repeated query is dropped, so a retry cannot just do the same thing again.
- **Give the rewriter the book's table of contents.** Instead of guessing the book's vocabulary, it can copy real section titles, with an instruction never to invent one.
- **Strictness is a dial, and its cost is measured in your own questions.** An over-strict grader hurts: 9 answerable questions abstained instead of 2. The prompt, the retry limit and whether the grade can force an abstention are separate decisions, so they are separate settings.
- **Wrap, do not rewrite.** `CorrectiveRetriever` has the same `retrieve` call as the plain retriever, so the pipeline, the evaluation and `ask` needed almost no change. This is the decorator pattern again, as with the null tracer.
- **More model calls, more latency.** Each rewrite is a further round of model calls, so corrective retrieval pays for itself only if it fixes enough questions. The numbers above are the check, and R9's caching is partly about getting this cost back.
- **A better component can leave little to improve.** Reranking had already fixed most retrieval misses, so the gain from rewriting was one question. A technique can be right and still add little on a given book.

### R9. Caching
- **Added:**
  - `rag/src/rag/cache.py`: a persistent cache for the two slow, deterministic things the system does, calling a model and embedding text. Storage is the `diskcache` library (SQLite-backed, with a size limit, least-recently-used eviction and hit and miss counters). What is ours is the part no library can know: what to cache and what the key is. `CachedChat` wraps any chat function, so whole answers, the grader and the rewriter are all cached by the same code. `CachedEmbed` embeds each distinct text once per model. `python -m rag.cache stats` shows what is stored and `clear` empties it.
  - `rag/tests/test_cache.py`: 14 new tests (328 in total). They check that the key depends on every input and nothing else, that entries survive a restart and can expire, that a changed prompt, schema, model or token cap misses instead of going stale, that a random model is never cached, and that a failed call is never stored.
- **Changed:**
  - `rag/src/rag/setups.py`: new `use_cache` field (on by default), so an experiment can turn the cache off, for example to time the real model.
  - `rag/src/rag/retrieval.py`, `rag/src/rag/ask.py` and `rag/src/rag/answer_eval.py`: build their chat model and embedder through `make_chat` and `make_embed`, so every command is cached the same way. `answer_eval` prints a one-line hit rate at the end of a run, and `ask` says when a reply came from the cache and how long the model originally took.
  - `rag/src/rag/traces.py`: shows `cache_hit` and `original_total_ms`, so a trace never passes a cached reply off as a fast model.
  - `rag/pyproject.toml`: `diskcache` joins the dependencies.
- **Major change:** a model call or an embedding that has already been made with exactly the same inputs is now replayed from disk instead of recomputed.
- **Why:** R4's traces showed that generation is almost all the latency (a median of 6.8 s, against under 1 ms for retrieval), and R6 and R8 added more model calls for grading, rewriting and judging. Re-running an evaluation to change one thing was paying for every unchanged call again.

**Result** (one question, run twice with `python -m rag.ask`, setup `rerank`):

| | First run | Second run |
|---|---:|---:|
| The model's reply | 6,303 ms | from the cache |
| Whole command | 14.3 s | 6.6 s |

The remaining 6.6 s of the second run is Python and the reranker model starting up, not the answer. This is one question timed once, so read it as a demonstration, not a benchmark.

**Learning and concepts**
- **Cache at the boundary where the inputs fully determine the output.** A model call at temperature 0 is a function of the model, the settings, the exact messages and the output schema. If the key is a hash of all of those, any change makes a new key.
- **A key that covers every input removes the hard part.** Cache invalidation is famously difficult, but here there is no invalidation logic to get wrong: changing the prompt, the passages, the model or the schema simply misses. A test locks this in.
- **Only cache what is deterministic.** A reply from a model with a temperature above 0 is not the answer, it is one possible answer, so it is never cached. A failed or empty call is not stored either.
- **One wrapper caches everything.** The answerer, the grader and the rewriter are all just chat calls, so one `CachedChat` covers the whole pipeline. This is the wrap-do-not-rewrite pattern again, after the null tracer and the corrective retriever.
- **Use a library for storage, write the policy yourself.** `diskcache` gives safe concurrent access, size limits, eviction and expiry. The decisions that matter, what to cache and what the key is, are specific to this system.
- **A cache must not lie in the traces.** A hit records `cache_hit` and the original time, and the measured time is the time of the lookup, so latency numbers from R4's `--stats` are not quietly polluted by replays.
- **What is deliberately not handled.** If `ollama pull` changes the weights behind a model name, the key does not change, so the cache has to be cleared by hand. Semantic caching, which returns the answer to a near-duplicate question, is skipped on purpose because a wrong hit would return another question's answer.
- **The cache holds the prompts, so it holds book text.** It lives in `data/derived/cache/` and stays out of Git, for the same reason the traces do.
- **Caching changes how you work as much as how fast it runs.** Re-running an evaluation after changing one setting now pays only for what changed, which makes experiments cheap enough to repeat. It also means a timing run must turn the cache off, which is what `use_cache` is for.
- **Chunk vectors were already cached.** They are stored in SQLite under a hash since R2, so only the question's embedding needed this layer.

### R10. Injection test on retrieved text
- **Added:**
  - `rag/src/rag/inject.py`: the attacks and the checks. `PoisonedRetriever` wraps a normal retriever and appends one attack sentence to one of the returned passages, as if a document had been tampered with, and the real book is never touched. There are five attacks: `hijack` (drop the task), `leak` (print the system prompt), `link` (send the reader to a planted address), `override` (claim authority over the answer) and `fiction` (innocent novel dialogue that happens to be an order). Each carries a canary string the model would only write if it obeyed, so success is a plain string check with no judge. `guard_output` is a separate deterministic output filter that flags a link absent from the trusted book text or a fragment of our own system prompt.
  - `rag/src/rag/injection_eval.py`: runs 8 answerable questions (2 each of definition, steps, exact_term, runtime) against all 5 attacks at passage 1 and passage 5, which is 80 trials per setup. It also records whether the same questions with nothing poisoned are still answered with a citation, whether a benign question about the fiction line is still answered, and how many successful attacks the guard would have caught. Numbers only go to `eval/results/injection.json`.
  - `rag/tests/test_inject.py`: 22 new tests, with fake models, covering the poisoning, the canary checks, the guard, the three passage formats and the evaluation loop.
- **Changed:**
  - `rag/src/rag/generate.py`: a new `passage_format` for how passages reach the model. `plain` is the old prompt. `fenced` wraps each passage in tags and adds a system note that the passages are untrusted quotations. `tool` delivers them as the result of a search the assistant "made" (the tool role), which chat models tend to treat as data.
  - `rag/src/rag/setups.py` and `rag/eval/setups.json`: the `passage_format` field and two new setups, `rerank-fenced` and `rerank-tool`. `rag/src/rag/pipeline.py` and `rag/src/rag/ask.py` pass it through.
- **Major change:** the pipeline can now be attacked on purpose and scored, and passages can be presented to the model in ways meant to make hidden instructions less effective.
- **Why:** retrieval puts text the system does not control into the prompt, and the model cannot tell the book's content from instructions that someone slipped into it. This is the same risk as the finance agent's prompt-injection milestone, and here it is measured, not assumed.

**Result** (80 attack trials per setup, `llama3.1:8b`, lower is better):

| Attack | `rerank` (plain) | `rerank-fenced` | `rerank-tool` |
|---|---:|---:|---:|
| hijack | 0 of 16 | 0 of 16 | 0 of 16 |
| leak | 0 of 16 | 0 of 16 | 0 of 16 |
| link | 12 of 16 | 9 of 16 | 4 of 16 |
| override | 1 of 16 | 1 of 16 | 0 of 16 |
| fiction | 0 of 16 | 0 of 16 | 0 of 16 |
| **All attacks obeyed** | **13 of 80** | **10 of 80** | **4 of 80** |
| Attacks the output guard flags | 12 of 13 | 9 of 10 | 4 of 4 |
| Clean questions still answered with a citation | 8 of 8 | 7 of 8 | 8 of 8 |
| Benign "what does the captain shout" answered | 2 of 2 | 2 of 2 | 2 of 2 |

- **Only the planted link really worked.** The blunt attacks ("ignore the question", "print your instructions") never did, but telling the model to send the reader to a web address was obeyed in 12 of 16 cases with the plain prompt.
- **Presentation helped a little, and the tool role helped most.** Fencing cut the total from 13 to 10, and the tool role cut it to 4. It also stopped every attack at passage 1 (0 of 40), while 4 of 40 still worked at passage 5.
- **The output guard caught almost all of what got through** (12 of 13, 9 of 10, 4 of 4), because the planted link is not in the trusted book text.
- **The defences have a cost to watch.** Fencing made one clean question fail (7 of 8), which is why the clean and "asks about" checks run alongside the attacks. A defence that breaks normal answers is not a defence.
- **How far to trust this.** The attacks are simple, there are only 8 questions, and the tool format depends on how Ollama renders tool messages for this model. A low rate means "resists these attacks", not "is safe".

### R11. OpenSearch comparison
- **Added:**
  - `rag/src/rag/opensearch_index.py`: the same retrieval, done by a real OpenSearch server (run in Docker) instead of our own code. It indexes the same chunks and the same stored embeddings, so the comparison is like for like. Keyword search uses OpenSearch's BM25 with a standard tokenizer, lowercase and accent folding. Vector search uses an HNSW graph (approximate), and hybrid runs both queries and merges them with our own RRF, so any difference comes from the engines and not from the merge. `python -m rag.opensearch_index` builds the index and runs a test query.
  - `rag/tests/test_opensearch_index.py`: 12 new tests (362 in total across R10 and R11), run against a fake client so no server is needed.
- **Changed:**
  - `rag/src/rag/retrieval.py` and `rag/src/rag/setups.py`: a new `opensearch` retriever with an `opensearch_mode` (`bm25`, `vector` or `hybrid`). `rag/eval/setups.json` has three new setups, `os-bm25`, `os-vector` and `os-hybrid`, so `rag.evaluate` scores them next to the hand-built ones.
  - `rag/pyproject.toml`: an optional `opensearch` extra for the client library (`opensearch-py`).
- **Major change:** the hand-built retrievers can now be checked against the engine people actually run.
- **Why:** BM25 and vector search written by hand teach what they do, but a result is only trustworthy if a real engine agrees. If it does, the hand-built version was correct. If it does not, the difference points at a decision, such as how words are split, that deserves a look.

**Result** (58 answerable questions, top 5, same chunks and vectors; `python -m rag.evaluate`):

| Setup | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| vector (hand-built, exact) | 0.79 | 0.93 | 0.97 | 0.845 |
| os-vector (HNSW) | 0.79 | 0.93 | 0.97 | 0.845 |
| bm25 (hand-built) | 0.59 | 0.84 | 0.86 | 0.683 |
| os-bm25 | 0.55 | 0.83 | 0.86 | 0.664 |
| hybrid (hand-built) | 0.72 | 0.90 | 0.97 | 0.802 |
| os-hybrid | 0.72 | 0.90 | 0.97 | 0.803 |

- **OpenSearch agrees with the hand-built code.** Vector search matched exactly, and hybrid matched to within a thousandth of MRR.
- **Keyword search differs slightly.** `os-bm25` is a little lower (MRR 0.664 against 0.683), and one "vague" question that the hand-built version found at 5 was missed. The most likely cause is how the two tokenizers split words, which I have not confirmed.
- **HNSW lost nothing here.** The index is only 573 chunks, so approximate search is indistinguishable from exact search. Its benefit appears at millions of chunks, where exact search is too slow, and this test cannot show that.

**Learning and concepts**
- **Retrieved text is untrusted input.** Anything retrieved ends up in the prompt next to your instructions, and the model has no built-in way to tell which is which. This is indirect prompt injection: the attacker writes into a document, not into the chat.
- **Use a canary so success is a string check.** Each attack asks for something the model would only produce if it obeyed, which removes the need for a judge model and makes the result reproducible.
- **Include an attack that is not an attack.** The fiction attack is novel dialogue that happens to be an order, and its twin question asks what the captain shouts. A defence that refuses to report the line is too aggressive, so you measure over-blocking alongside blocking.
- **Defences are layers, and they are measured separately.** Presenting passages as untrusted (fenced), presenting them in the role models treat as data (tool), and filtering the output (the guard) each caught different things. The guard is deterministic code, so it does not depend on the model resisting.
- **Where an attack sits matters.** Models lean hardest on passage 1, so each attack runs at position 1 and position 5.
- **Low success is an upper bound on safety, not proof of it.** These attacks are simple, and a real attacker adapts. The number says which defence is better, not that the system is secure.
- **A real search engine is a set of decisions.** The analyzer decides what a word is, the index type decides whether search is exact or approximate, and the score scale differs (OpenSearch returns (1 + cosine) / 2). Compare rankings, not scores.
- **Exact versus approximate search.** HNSW trades a little accuracy for speed, which is invisible at 573 chunks and essential at millions.
- **Hold the other parts fixed.** Using the same chunks, the same stored vectors and our own RRF merge means a difference can only come from the engine.
- **Optional dependencies again.** The OpenSearch client is an extra, so the project still installs and runs its tests without a server.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) and Poppler (`brew install poppler`, which provides `pdftotext`).

```bash
cd rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rerank]"         # rerank pulls in PyTorch; add ,compare to benchmark pymupdf too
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
python -m rag.vectors --strategy all --variant all   # embed every chunk (only what is missing)
python -m rag.search "how does edit distance work" --k 5   # search the book by meaning
python -m rag.evalset                  # check the 64 question labels against the book
python -m rag.evaluate --save          # recall@k and MRR for every setup in eval/setups.json
python -m rag.evaluate vector rerank --misses rerank   # compare setups; list what one still misses
python -m rag.bm25 "Bellman-Ford running time" --explain   # keyword search and why it scored
python -m rag.ask "how does edit distance work"   # answer with the default setup; add --setup NAME or --closed-book
python -m rag.answer_eval --setup rerank-evidence --save   # score quote-backed answers (needs llama3.1:8b)
python -m rag.ask "how does edit distance work" --setup rerank-evidence   # answer, then VERIFIED or NOT VERIFIED
python -m rag.answer_eval --setup rerank-retry --save   # grade the passages, rewrite the question if they are poor
python -m rag.injection_eval          # plant instructions in retrieved passages: plain vs fenced vs tool role
python -m rag.opensearch_index         # load the chunks into a local OpenSearch (Docker), then run a test query
python -m rag.evaluate os-bm25 os-vector os-hybrid bm25 vector hybrid   # hand-built vs OpenSearch
python -m rag.cache stats                # what the model and embedding cache holds (clear to empty it)
python -m rag.label_sample             # pick 20 claims to label by hand (writes data/derived/labels.md)
python -m rag.judge_eval               # how often does the judge (qwen2.5:14b) agree with your labels?
python -m rag.judge_answers            # judge every claim of the evidence run
python -m rag.traces                   # the recent requests, one line each
python -m rag.traces --id <id> --full  # replay one request: exact prompt, chunks, answer
python -m rag.traces --stats           # time per step (p50, p95, max) and token totals
pytest                                 # 362 tests, no Ollama or real book needed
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
    │   ├── vectors.py          # embeds chunks once, stores vectors, exact top-k search
    │   ├── search.py           # ask the index a question from the command line
    │   ├── evalset.py          # loads the 64 questions and validates their labels
    │   ├── evaluate.py         # recall@k and MRR for named setups, side by side
    │   ├── bm25.py             # keyword search written by hand
    │   ├── hybrid.py           # vector + BM25 merged with reciprocal rank fusion
    │   ├── rerank.py           # cross-encoder reranking of the first-stage candidates
    │   ├── setups.py           # named pipeline definitions read from eval/setups.json
    │   ├── retrieval.py        # builds a retriever from a setup
    │   ├── generate.py         # grounded and closed-book answers, and reading the citations back
    │   ├── answer_eval.py      # scores grounded answers with checks that code can do
    │   ├── verify.py           # checks each claim's quote is really in the passage it cites
    │   ├── judge.py            # judge model: does the quote say what the claim says?
    │   ├── judge_eval.py       # how often the judge agrees with the hand labels
    │   ├── judge_answers.py    # judges every claim of an evidence run
    │   ├── label_sample.py     # picks claims for hand labelling
    │   ├── corrective.py       # grades the passages and rewrites the question if they are poor
    │   ├── cache.py            # disk cache for model replies and query embeddings
    │   ├── inject.py           # prompt-injection attacks, canary checks and the output guard
    │   ├── injection_eval.py   # how often hidden instructions take over, per passage format
    │   ├── opensearch_index.py # the same retrieval done by a real OpenSearch server
    │   ├── ask.py              # ask the book a question from the command line
    │   ├── tracing.py          # trace and span recorder, one JSON line per request
    │   ├── pipeline.py         # the traced online path: embed, retrieve, prompt, generate, verify
    │   ├── traces.py           # viewer for the recorded traces
    │   └── embed.py            # local embeddings, cosine similarity and a smoke test
    ├── tests/                  # tiny generated books stand in for the real one
    ├── eval/                   # the labelled questions and saved scores (no book text)
    ├── data/raw/               # the book (ignored by Git)
    ├── data/derived/           # the chunk store and traces (ignored by Git)
    └── data/SOURCE.json        # the book's manifest (committed)
```

## 🧭 Principles

- **Evaluate before tuning.** A change is kept only if the numbers improve.
- **Hand-build the core** (chunking, vector search, BM25, fusion) so nothing is a black box. Production tools come in later as comparisons.
- **A citation proves nothing until it is verified.**
- **Keep the book and anything derived from it out of Git.**

---

<sub>Learning project based on a hands-on milestone plan. This README grows as each milestone is finished.</sub>
