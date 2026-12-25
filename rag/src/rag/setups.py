"""A setup is the complete definition of one retrieval-and-answer pipeline, with a name.

Instead of describing an experiment with a dozen command-line flags, we give it a name in `eval/setups.json`:

    {"default": "rerank",
     "setups": {"vector": {},                                         # all defaults
                "rerank": {"retriever": "rerank", "note": "..."}}}    # change only what differs

and every command takes that name:  python -m rag.evaluate vector rerank     python -m rag.ask "..." --setup rerank

The file is committed, so each result can be traced to an exact, reviewable definition. A misspelt field or an
invalid value is rejected with a clear error instead of being silently ignored.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from rag.chunk import STRATEGIES
from rag.embed import DEFAULT_MODEL
from rag.generate import ANSWER_FORMATS, DEFAULT_LLM, PASSAGE_FORMATS
from rag.rerank import DEFAULT_RERANKER
from rag.vectors import VARIANTS

DEFAULT_SETUPS = Path(__file__).resolve().parents[2] / "eval" / "setups.json"
RETRIEVERS = ("vector", "bm25", "hybrid", "rerank", "opensearch")
OPENSEARCH_MODES = ("bm25", "vector", "hybrid")
FIRST_STAGES = ("vector", "hybrid")
TEXT_KINDS = {"section", "intro"}                 # everything except the Exercises chunks


@dataclass(frozen=True)
class Setup:
    name: str = ""
    retriever: str = "vector"            # vector | bm25 | hybrid | rerank
    strategy: str = "structure"          # which chunking: structure | recursive | fixed
    variant: str = "plain"               # what text is embedded: plain | prefix | prefix+breadcrumb
    exercises: bool = False              # search the Exercises chunks too
    k: int = 5                           # passages handed to the answering model
    pool: int = 20                       # hybrid and rerank: candidates taken from each earlier stage
    rrf_k: int = 60                      # hybrid: the RRF constant
    first_stage: str = "vector"          # rerank: where the candidates come from (vector | hybrid)
    bm25_breadcrumb: bool = True         # bm25 and hybrid: also index each chunk's 'Chapter > Section' header
    rerank_breadcrumb: bool = True       # rerank: the reranker also reads that header
    max_retries: int = 0                 # corrective retrieval: rewrite-and-retry this many times if the grader says the
                                         # passages are not enough (0 = off); the model that grades and rewrites is `llm`
    rewrite_with_contents: bool = False  # corrective retrieval: show the rewriter the book's table of contents
    abstain_when_unsure: bool = False    # corrective retrieval: if the grader still says no after every retry, answer
                                         # NOT COVERED without asking the model (False: the model still gets the passages)
    opensearch_mode: str = "hybrid"      # opensearch: which search OpenSearch runs (bm25 | vector | hybrid); needs a running
                                         # server loaded with `python -m rag.opensearch_index`
    reranker: str = DEFAULT_RERANKER     # rerank: the cross-encoder model
    embedding_model: str = DEFAULT_MODEL
    llm: str = DEFAULT_LLM               # the model that writes answers
    answer_format: str = "prose"         # prose: answer with [n] markers | evidence: the answer must also quote its proof
    passage_format: str = "plain"        # how passages reach the model: plain | fenced (tagged, untrusted) | tool (as a tool result)
    use_cache: bool = True              # replay identical model and embedding calls from data/derived/cache/ (rag.cache)
    llm_timeout_s: float = 180.0         # give up waiting for the model after this many seconds
    llm_max_tokens: int = 800            # longest answer the model may write (stops a repetition loop)
    note: str = ""

    def __post_init__(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(f"setup {self.name!r}: {message}")
        check(self.retriever in RETRIEVERS, f"retriever must be one of {RETRIEVERS}, not {self.retriever!r}")
        check(self.strategy in STRATEGIES, f"strategy must be one of {list(STRATEGIES)}, not {self.strategy!r}")
        check(self.variant in VARIANTS, f"variant must be one of {list(VARIANTS)}, not {self.variant!r}")
        check(self.opensearch_mode in OPENSEARCH_MODES, f"opensearch_mode must be one of {OPENSEARCH_MODES}, not {self.opensearch_mode!r}")
        check(self.first_stage in FIRST_STAGES, f"first_stage must be one of {FIRST_STAGES}, not {self.first_stage!r}")
        check(self.answer_format in ANSWER_FORMATS, f"answer_format must be one of {ANSWER_FORMATS}, not {self.answer_format!r}")
        check(self.passage_format in PASSAGE_FORMATS, f"passage_format must be one of {PASSAGE_FORMATS}, not {self.passage_format!r}")
        check(self.k >= 1 and self.pool >= 1 and self.rrf_k >= 1, "k, pool and rrf_k must be positive")
        check(0 <= self.max_retries <= 5, f"max_retries must be between 0 and 5, not {self.max_retries}")
        check(self.llm_timeout_s > 0 and self.llm_max_tokens >= 1, "llm_timeout_s and llm_max_tokens must be positive")
        check(self.retriever != "rerank" or self.pool >= self.k, f"pool ({self.pool}) must be at least k ({self.k}) to rerank")

    @property
    def kinds(self) -> set[str] | None:
        """Chunk kinds to search: None means everything, including exercises."""
        return None if self.exercises else TEXT_KINDS

    def to_dict(self) -> dict:
        return asdict(self)


def parse_setups(data: dict) -> tuple[dict[str, Setup], str]:
    """{name: Setup} and the default name, from the parsed JSON. Raises ValueError on anything unrecognised."""
    allowed = {f.name for f in fields(Setup)} - {"name"}
    raw = data.get("setups")
    if not isinstance(raw, dict) or not raw:
        raise ValueError('the file needs a non-empty "setups" object')
    setups = {}
    for name, body in raw.items():
        unknown = set(body) - allowed
        if unknown:
            raise ValueError(f"setup {name!r}: unknown field(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
        setups[name] = Setup(name=name, **body)
    default = data.get("default", next(iter(setups)))
    if default not in setups:
        raise ValueError(f'"default" names {default!r}, which is not one of {list(setups)}')
    return setups, default


def load_setups(path: Path = DEFAULT_SETUPS) -> tuple[dict[str, Setup], str]:
    return parse_setups(json.loads(Path(path).read_text(encoding="utf-8")))


def get_setup(name: str | None = None, path: Path = DEFAULT_SETUPS) -> Setup:
    setups, default = load_setups(path)
    name = name or default
    if name not in setups:
        raise ValueError(f"no setup named {name!r}; available: {', '.join(setups)}")
    return setups[name]
