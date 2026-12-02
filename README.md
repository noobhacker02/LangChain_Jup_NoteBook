# LangChain_Jup_NoteBook

A single Jupyter notebook that walks through the basics of building LLM apps with [LangChain](https://www.langchain.com/) and Google Gemini: prompts, chains, conversational memory, RAG over a PDF, a simple answer check, query rewriting, tool-using agents and a keyword-based router.

The notebook is [Langchain.ipynb](Langchain.ipynb). It is written as personal learning notes, so cells build on each other and some are small variations of the same idea.

## What the notebook covers

| Section (notebook headings) | What the code does |
|---|---|
| Setup | Loads `GOOGLE_API_KEY` from a `.env` file and lists the Gemini models available to your key. |
| Base, Prompt Template | Calls `ChatGoogleGenerativeAI` (`gemini-2.0-flash`) and builds `PromptTemplate` / `ChatPromptTemplate` prompts. |
| Chains | `prompt \| llm` pipelines, and `LLMChain` with `ConversationBufferMemory` so the model remembers earlier turns. |
| Dynamic prompt using history | A hand-written `chat()` function and an `LLMChain` version, both with `{style}` and `{wording}` placeholders in the system prompt. |
| LLM with RAG, no history | Loads a PDF with `PyPDFLoader`, splits it (`CharacterTextSplitter`, 1000/100), embeds it with `sentence-transformers/all-MiniLM-L6-v2`, indexes it in FAISS and answers through `RetrievalQA` with source documents. |
| Evaluating procedures | Prints the sources for an answer, a console "was this helpful?" prompt, and a `QAEvalChain` that asks Gemini to grade the answer against a reference answer. |
| Query rewriters | An `LLMChain` rewrites a vague question into a retrieval-friendly one before it goes to the RAG chain. |
| Basic tools with agent | A conversational agent with a `Calculator` tool and a `WebSearch` tool. **The web search is a stub** that returns a "Simulated search results" string. |
| History chat with tools and agents | Three variants of a keyword router: maths expressions go to a calculator agent, messages mentioning pdf/document/book/chapter go to the RAG chain, everything else goes to the conversational chain. |

## Tech stack

Python, LangChain (`langchain`, `langchain-community`), `langchain-google-genai`, `google-generativeai`, Google Gemini, FAISS (`faiss-cpu`), `pypdf`, `sentence-transformers`, python-dotenv, Jupyter.

## Setup

```bash
pip install langchain langchain-community langchain-google-genai google-generativeai python-dotenv pypdf faiss-cpu sentence-transformers jupyter
```

Create a `.env` file next to the notebook with your Google AI Studio key:

```
GOOGLE_API_KEY=your_key_here
```

For the RAG and router sections, put a PDF named `SurroundedbyIdiots.pdf` in the same folder as the notebook, or change the file name in those cells. The PDF is not included in this repository.

Then run `jupyter notebook Langchain.ipynb` and execute the cells in order.

## Saved results

The saved outputs show that the notebook ran with Gemini on the author's machine, for example:

- The model list printed in the setup cell includes `gemini-2.5-flash`.
- The RAG chain answered "What are the 4 personality types?" from the PDF, and the `QAEvalChain` cell graded that answer `CORRECT` against a short reference answer (one example, not a benchmark).
- The calculator agent answered `25*7` with `175`.

## Notes and limitations

- The code uses the classic LangChain API (`LLMChain`, `initialize_agent`, `ConversationBufferMemory`, `langchain.vectorstores`). The saved outputs include LangChain deprecation warnings, and newer major versions of LangChain may have removed these imports. If you hit an `ImportError`, install an older `langchain` release.
- The `Calculator` tool uses Python `eval` on model-provided text. This is fine for a demo but not safe for untrusted input.
- Some example prompts and outputs in the notebook are deliberately rude or provocative (testing system-prompt styles). Edit them freely.
- The `%pip install` cells in the notebook install `faiss-cpu`, `pypdf` and `sentence-transformers`.
- No LICENSE file is included in this repository.
