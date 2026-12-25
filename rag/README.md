# rag: the Python package

This folder holds the code, tests and evaluation data for the Algorithm Study Assistant.

- **What the project is, how it works and the results:** [../README.md](../README.md)
- **How it was built, milestone by milestone, with what we learnt:** [../CHANGELOG.md](../CHANGELOG.md)

Quick start (details in the main README):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rerank]"
pytest                          # 362 tests; no Ollama or real book needed
python -m rag.ask "how does edit distance work"
```
