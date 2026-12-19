# Ask the Repo (Backend)

Paste a GitHub repo link, then ask questions about the code in plain English.

Frontend repo: https://github.com/Suyash-jalan/ask-the-repo---frontend

When someone joins a company, understanding an unfamiliar codebase can take days or weeks. Ask the Repo tries to shorten that. It clones a repository, indexes the code, and answers questions like "how does login work?" using the actual code as context.

This repo is the backend: cloning, chunking, embedding, retrieval and the LLM answer pipeline.

## How it works

1. The user gives a GitHub repo URL.
2. The repo is cloned and its code is split into chunks.
3. Each chunk is converted into an embedding and stored for search.
4. When the user asks a question, the most relevant chunks are retrieved.
5. The question and the retrieved code are sent to an LLM, which answers from that code.

## The two problems I worked on

### 1. Code can't be split like normal text

A normal text splitter cuts after a fixed number of characters. On code, this cuts functions in half. One chunk gets the top of a function and another gets the bottom, so retrieval returns fragments and the LLM answers from incomplete context.

Fix: I split code at function and class boundaries instead of by character count, so each chunk is a complete unit.

### 2. Big repos are slow

For a large repo, cloning, chunking, embedding and searching all take time, and the user has to wait before asking anything. I worked on reducing the work done on large repos so that indexing finishes sooner.

## Project files

| File | What it does |
|------|--------------|
| `api.py` | The API the frontend talks to |
| `session.py` | Handles a repo session (indexing and question answering) |
| `requirements.txt` | Python dependencies |
| `.env.example` | Example of the environment variables needed |

## Getting started

Requirements: Python 3 and Git.

```bash
git clone https://github.com/Suyash-jalan/ask-the-repo---backend.git
cd ask-the-repo---backend
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own keys. The `.env` file is not committed.

```bash
cp .env.example .env
```

Then start the API by running `api.py`. The frontend repo has a simple web page that connects to it.

## Current limits

- I have tested it by hand on a few repos, but I have not run a formal benchmark yet.
- Questions that need many files together, like "everything that calls this function", are still hard, because each chunk is retrieved on its own.

## Next steps

- Build a test set of about 20 questions on a repo I know well, to compare chunking methods with real numbers.
- Time each stage of the pipeline before optimizing further.
- Add import and dependency information so cross-file questions work better.

## Author

Suyash Jalan | https://www.linkedin.com/in/suyash-jalan
