Ask the Repo (Backend)

Paste a GitHub repo link, then ask questions about the code in plain English.

Frontend repo: https://github.com/Suyash-jalan/ask-the-repo---frontend

When someone joins a company, understanding an unfamiliar codebase can take days or weeks. Ask the Repo shortens that: it clones a repository, indexes the code, and answers questions like "how does login work?" using the actual code as context.

This repo is the backend: cloning, chunking, embedding, retrieval, and the LLM answer pipeline.

Demo

<!-- Add a screenshot or GIF at docs/demo.gif, or delete this line -->
How It Works
GitHub URL -> Clone -> Filter files -> Chunk code -> Embed -> Vector index
                                                                  |
User question -> Embed question -> Retrieve top chunks -> LLM -> Answer + sources
Clone: [shallow clone with --depth 1, since full history is not needed]
Filter: [skips node_modules, build folders, images, lock files and other non-code files]
Chunk: splits code at function and class boundaries, not by character count
Embed: converts each chunk into a vector using [embedding model]
Retrieve: finds the most relevant chunks using [FAISS / Chroma / other]
Answer: sends the question and retrieved code to [LLM], which answers using only that context
The Two Problems This Project Solves
1. Code is not normal text

Standard text splitters cut every N characters. On code, that slices functions and classes in half, so retrieval returns fragments (a body without its signature, or half the logic) and the LLM answers from incomplete context.

Solution: parse the code with [tree-sitter / Python ast / other] and split at function and class boundaries, so every chunk is a complete unit. Each chunk stores metadata ([file path, function name, line range]) so answers can point to real locations.

2. Big repos are slow

Cloning, chunking, embedding and searching a large repo takes time, and the user cannot ask anything until it finishes.

Solution (stage by stage):

[Shallow clone instead of full history]
[Skip files that are not source code]
[Embed in batches instead of one chunk at a time]
[Use a vector index so search is a lookup, not a scan of everything]
[Cache indexed repos so the same repo is not processed twice]

Keep only the items you actually implemented.

Tech Stack
Part	Tool
Language	[Python / Node.js / other]
API framework	[FastAPI / Flask / Express]
Code parsing	[tree-sitter / ast]
Embeddings	[model name]
Vector store	[FAISS / Chroma / other]
LLM	[model name]
Getting Started
Prerequisites
[Python 3.x / Node 18+]
Git
An API key for [LLM / embedding provider]
Setup
bash
git clone [backend repo link]
cd [repo folder]

# install dependencies
[pip install -r requirements.txt]
Environment variables

Create a .env file (never commit it):

[LLM_API_KEY]=your_key_here
Run
bash
[uvicorn main:app --reload]

The API runs at http://localhost:[port].

API Endpoints
Method	Endpoint	Description
POST	[/index]	Takes a GitHub repo URL, clones and indexes it
POST	[/ask]	Takes a question, returns an answer with source files
<!-- Adjust to match your actual routes -->
Current Limits
I have tested it by hand on [repos you tried] and have not yet run a formal benchmark.
Questions that span many files (for example, everything that calls a function) are still hard, because chunks are retrieved independently.
Very large functions may be [split further / truncated] to fit embedding limits.
Only [list the languages you support] are parsed by structure. [Other files fall back to plain text splitting.]
Next Steps
Build a test set of about 20 questions on a repo I know well, to compare chunking methods with real numbers
Time each pipeline stage before optimizing further
Add import and dependency information to answer cross-file questions
