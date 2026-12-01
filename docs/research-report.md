# Final validation of Resume Ranking Lab

## Question

How well do lexical, semantic and hybrid methods rank the full resumes bundled with the repository for eight different job profiles?

## Corpus and ingestion

The validation used 20 unique full PDF documents. The 20 PDFs inside `Resumes.zip` matched the standalone copies byte for byte. The ZIP also contained a directory entry. Both input paths extracted identical page text for every resume, with zero parsing failures. The benchmark counts each PDF once and assigns IDs R01 through R20 in case-insensitive filename order.

## Evaluation design

Eight job profiles were authored for roles represented in the collection. Each contains two required qualifications and one preferred qualification. Every method ranked the same 20 resumes for each profile, giving 160 job–resume relevance judgments. An assistant reviewed the extracted text and assigned reference grades using evidence of demonstrated work. The same grades were used for all methods. Grade 0 means no demonstrated relevant work, grade 1 means partial relevance, grade 2 means both required qualifications are demonstrated, and grade 3 includes the preferred qualification.

The primary metric is mean nDCG@5, which rewards placing higher grades near the top. Recall@5 measures the portion of grade-2 and grade-3 resumes retrieved in the top five. The hybrid combined 25% BM25 and 75% MiniLM similarity using a fixed weight.

## Results


| Method | Mean nDCG@5 | Mean Recall@5 |
| --- | ---: | ---: |
| Pairwise 70/30 baseline | 0.925 | 1.000 |
| TF-IDF | 0.922 | 1.000 |
| BM25 | 0.935 | 1.000 |
| Sentence embeddings | 0.929 | 1.000 |
| Hybrid | 0.953 | 1.000 |

The hybrid had the highest mean nDCG@5. All five methods returned every grade-2 and grade-3 resume in the top five. The Data Analyst profile shows why nDCG still matters. Every method put the grade-2 resume ahead of the grade-3 resume, and BM25 ordered the overall top five slightly better than the hybrid (0.818 versus 0.806). [Per-role results](final-results.csv)

## Scope of the results

The scores describe this repository’s collection. The job profiles were authored for the corpus and the grades came from one assistant review pass. The collection includes example resumes and spans several unrelated roles, and each role has only one or two grade-2 or grade-3 resumes. That makes top-five recall easier to saturate. The evaluation establishes ingestion consistency and compares rankers on the same documents. Generalization to other candidate pools and agreement between independent reviewers were outside this validation.

## Two-stage retrieval experiment

The extended benchmark compares first-stage sentence embeddings with a cross-encoder that scores each job and shortlisted passage together. Candidates outside the shortlist retain their first-stage order. Alongside nDCG@5 and Recall@5, the script reports Precision@5, mean reciprocal rank and per-job ranking time. The name sensitivity audit swaps two fictional name headers while holding the remainder of each resume fixed, then measures rank movement and top-five membership changes. Larger or more diverse samples are needed to draw conclusions about demographic fairness.

| MiniLM pipeline | nDCG@5 | Recall@5 | Precision@5 | MRR | Mean seconds per job |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retrieval only | 0.929 | 1.000 | 0.275 | 1.000 | 7.27 |
| Rerank top 10 | 0.942 | 1.000 | 0.275 | 1.000 | 11.97 |

On the same eight job profiles, reranking added 0.013 mean nDCG@5 and roughly 4.7 seconds per job on this machine. Reranking lowered Data Analyst nDCG@5 from 0.806 to 0.769. The earlier hybrid still had the highest measured mean nDCG@5 at 0.953.

| Embedding backbone | Retrieval nDCG@5 | Recall@5 | Precision@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| MiniLM | 0.929 | 1.000 | 0.275 | 1.000 |
| BGE-base | 0.875 | 1.000 | 0.275 | 0.875 |
| E5-base | 0.914 | 1.000 | 0.275 | 1.000 |

MiniLM led the standalone embedding comparison. BGE and E5 reused document embeddings across jobs, so the CSV marks those timings separately from the uncached MiniLM runs.

Under the fictional header swap, mean absolute rank movement was 0.800 positions for retrieval and 0.675 after reranking. The largest observed movement was six and seven positions, respectively. Each method exchanged one top-five candidate across the eight jobs. [Per-job pipeline and audit results](pipeline-comparison.csv)

A separate masking run changed text in 19 of the 20 resumes using explicit name fields or spaCy header detections. In MiniLM retrieval, the mean absolute movement was 0.988 positions, with a maximum of six. There were four top-five membership changes across eight profiles, counting entries and exits separately. Header detections are approximate and this run measures sensitivity to the masking procedure. [Per-job pipeline and audit results](pipeline-comparison.csv)

## References

- Järvelin and Kekäläinen (2002) introduced cumulative gain measures for graded retrieval evaluation. [Cumulated Gain-based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418)
- Thakur et al. (2021) compared lexical and dense retrieval on shared evaluation pools. [BEIR](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html)
