# Resume Ranking Lab

A Python and Streamlit app that ranks resumes against a job description and shows the PDF evidence behind requirement matches. It supports lexical and semantic retrieval, optional cross-encoder reranking, and local AI-assisted review.

**At a glance** · 20 full PDFs · 8 job profiles · 160 document–job judgments · 8 ranking configurations · **0.953 best mean nDCG@5**

[App screenshots](#app-screenshots) · [Results](#model-comparison) · [Evaluation](#how-we-evaluated) · [Run locally](#run-locally) · [Video walkthrough](docs/demo.mp4)

## What we built

1. **Upload and parse.** Accept PDFs, JPGs or ZIPs, extract text by page, and optionally run English or French OCR. Identify resume sections and keep their source page numbers.
2. **Retrieve and rerank.** Compare lexical scores, embedding similarity, or a lexical–semantic hybrid. Optionally rerank the retrieved shortlist while preserving the original order of candidates below it.
3. **Review the evidence.** Inspect phrase matches, possible semantic matches, and requirements with no evidence found. A local Qwen model can assess excerpts and export a structured JSON review for human verification.

```mermaid
flowchart LR
    A["Job requirements + PDF, JPG or ZIP uploads"] --> B["Page text and optional OCR"]
    B --> C["Lexical, semantic or hybrid retrieval"]
    C --> D["Optional cross-encoder reranking"]
    C --> E["Ranked resumes"]
    D --> E
    E --> F["Page-linked evidence and human review"]
    F --> G["Optional local Qwen review and JSON export"]
```

## Model comparison

Mean scores across the **same eight job profiles**. Higher nDCG@5 means the top five are closer to the order implied by the graded relevance labels.

| Configuration | Method | nDCG@5 | Recall@5 |
| --- | --- | ---: | ---: |
| Pairwise 70/30 baseline | Keyword coverage + pairwise TF-IDF | 0.925 | 1.000 |
| Shared TF-IDF | Corpus-level TF-IDF with cosine similarity | 0.922 | 1.000 |
| BM25 | Lexical retrieval | 0.935 | 1.000 |
| MiniLM | Sentence embeddings | 0.929 | 1.000 |
| BGE-base | Sentence embeddings | 0.875 | 1.000 |
| E5-base | Sentence embeddings | 0.914 | 1.000 |
| MiniLM + cross-encoder | Rerank the top 10 retrieved resumes | 0.942 | 1.000 |
| **BM25 + MiniLM** | **25% BM25 + 75% MiniLM hybrid** | **0.953** | **1.000** |

The hybrid had the highest average nDCG@5. Adding the cross-encoder raised MiniLM from **0.929 to 0.942**, with mean ranking time rising from **7.27 to 11.97 seconds per job** in that paired run. Precision@5 remained **0.275** and MRR remained **1.000**. [Baseline CSV](docs/final-results.csv) · [Pipeline comparison CSV](docs/pipeline-comparison.csv)

## How we evaluated

- **Corpus.** The ZIP contained byte-for-byte copies of the 20 standalone PDFs. The single-file and ZIP upload paths produced identical page text for all 20 resumes, so each document was counted once.
- **Reference grades.** Each resume was judged against all eight authored job profiles. One assistant review pass graded demonstrated qualifications from 0 to 3 using two required criteria and one preferred criterion.
- **Metrics.** nDCG@5 measures the order of graded results. Recall@5 counts how many grade-2 and grade-3 resumes appear in the top five. The extended benchmark also records Precision@5, MRR, and runtime.
- **Name sensitivity.** Swapping fictional header names and masking detected names changed some ranks. Detected-name masking moved a candidate by up to six positions. This measures sensitivity to the masking procedure. [Research report and limitations](docs/research-report.md)

Each profile had only one or two resumes graded 2 or 3, making it easier for every method to reach 1.000 Recall@5. The results describe this collection.

## Technology stack

| Layer | Technology |
| --- | --- |
| App | Python, Streamlit |
| Document processing | pypdf, optional PDFium and Tesseract OCR, optional spaCy header name detection |
| Lexical matching | scikit-learn TF-IDF, BM25, keyword coverage |
| Semantic retrieval | Sentence Transformers with MiniLM, BGE-base and E5-base, plus NumPy or FAISS |
| Reranking | MS MARCO MiniLM cross-encoder |
| Evidence review | Page-linked excerpts, optional local Qwen 2.5 through Transformers, JSON export |
| Evaluation | Python benchmark CLIs, per-job CSVs, regression tests |

## App screenshots

**Model settings and job requirements**

![Running Streamlit app with FAISS and cross-encoder reranking settings](docs/images/model-settings.png)

**Cross-encoder results.** The first 10 rows of the Data Analyst ranking after MiniLM retrieval, FAISS search, and top-10 reranking. Candidates appear by ID.

![Streamlit ranking table for the bundled benchmark, showing candidate IDs and reference relevance grades](docs/images/ranked-shortlist.png)

**Requirement evidence** from an example PDF. The app shows the page containing matching text and marks the preferred AWS requirement as having no evidence found.

![Streamlit evidence panel showing a page-one match for machine learning and no evidence for AWS deployment](docs/images/requirement-evidence.png)

## Run locally

From the repository root in PowerShell, use Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

Enter one requirement per line. Use the optional **Required:** and **Preferred:** prefixes. Upload PDFs, JPGs or ZIPs, select **Rank candidates**, then open a résumé under **Requirement evidence**. The batch limit is 100 files or 50 MB. Each document is limited to 10 MB and each PDF to 20 pages. JPG input requires OCR.

Install `requirements-semantic.txt` for the embedding models, cross-encoder and Qwen. Install `requirements-vision.txt` for FAISS, spaCy and the OCR adapter. OCR also requires Tesseract on `PATH`. To enable optional name detection, install `en_core_web_sm` with `python -m spacy download en_core_web_sm` in the same environment. Model inference runs locally. The first use may download model weights. [Tesseract setup](https://github.com/tesseract-ocr/tessdoc/blob/main/Installation.md)

## Reproduce the experiments

The original corpus is kept locally. Reproducing the published numbers requires the original `Resumes/` folder and `Resumes.zip`. Upload mode works with other PDFs.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-semantic.txt
.\.venv\Scripts\python final_validation.py --semantic
.\.venv\Scripts\python compare_pipeline.py --models MiniLM --rerank --top-k 10 --audit-names
.\.venv\Scripts\python compare_pipeline.py --models BGE E5 --reuse-passages --output embedding-comparison.csv
.\.venv\Scripts\python -m unittest -v
```

Use `--fixtures` for the built-in benchmark fixtures when the original corpus is unavailable and `--offline` when model files are cached. Add `--audit-removal` with the English spaCy model installed to compare original rankings with detected names masked. Reuse-passage timings should be compared only with runs using the same setting.

[Research report](docs/research-report.md) · [Independent-review protocol](docs/validation.md) · [Video walkthrough of the initial five-method comparison](docs/demo.mp4)

## Expanded validation

The follow-up adds a French document study, dense candidate pools, rank-by-rank reranker diagnostics, and controlled name and pronoun tests. The French study requires independently completed human ratings before ranking scores or reviewer agreement can be reported. [Follow-up results](docs/evaluation-followup.md) · [French study protocol](docs/french-study.md)
