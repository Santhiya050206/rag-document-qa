# AI Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) app. Upload PDF documents (invoices, policies, manuals) and ask questions in plain English. Answers are generated only from the uploaded documents, and each answer shows its source file and page.

![Demo](screenshots/demo.png)
![Answers only from your documents](screenshots/not-in-docs.png)

## How it works

1. **Extract:** text is read from each PDF page (file name and page number are kept).
2. **Chunk:** text is split into ~800-character chunks with 150-character overlap.
3. **Embed and store:** each chunk is converted to an embedding (`all-MiniLM-L6-v2`) and stored in a FAISS vector database.
4. **Retrieve:** the user's question is embedded and the 4 most similar chunks are retrieved.
5. **Generate:** the chunks and question are sent to an LLM with a prompt that restricts the answer to the provided context.
6. **Cite:** the answer is shown with the source document and page.

## Tech stack

Python, LangChain, FAISS, sentence-transformers, Gemini API, Streamlit

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # Mac/Linux: cp .env.example .env
# open .env and add your API key
streamlit run app.py
```

## Usage

1. Upload one or more PDFs in the sidebar and click **Process documents**.
2. Ask questions in the chat box.
3. Check the sources shown under each answer.

## Limitations

- Scanned (image-only) PDFs are not supported because there is no OCR.
- The index is kept in memory and is rebuilt each time documents are processed.
- Answer quality depends on chunk size, the embedding model and the LLM used.

## Possible improvements

Re-ranking, saving the index to disk, supporting DOCX/TXT files, and an evaluation set of questions to measure accuracy.
