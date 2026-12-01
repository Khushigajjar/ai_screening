# Follow-up evaluation

## Larger French study and reviewer agreement

The private Kaggle collection contains 100 files and one byte-identical duplicate. Project coordination and logistics were selected because they had the most role-specific signals among the readable PDFs. The extraction and review workflow supports PDFs, JPGs and French OCR. The two job profiles and hybrid weight are fixed before grades are collected. The model comparison will use text checked for extraction quality and identifying details. [Preparation, rubric and reviewer protocol](french-study.md)

French and English OCR recovered usable text for all 42 files that needed it, yielding 99 redaction drafts after byte-level deduplication. The pool contains 65 PDFs and 34 JPGs. The primary worksheet contains 198 assignments across two jobs. The secondary worksheet contains 50 overlapping assignments. An automated check found no normalized full-name matches against the filenames after redaction. Each draft still requires review for OCR quality and identifying details that the automated check could miss.

The evaluation reports exact agreement and linear weighted Cohen’s kappa on pairs rated independently by both reviewers. It also exports agreement per job and accepts adjudicated grades separately. Human ratings and the resulting French ranking scores remain pending.

## Stress test with more relevant candidates

Two authored French scenarios each contain 32 synthetic candidates, including 16 with grade 2 or 3, eight partial matches and eight grade-0 candidates. The examples include paraphrases, direct statements of work, irrelevant experience and keyword-heavy statements of interest. The theoretical maximum Recall@10 is 0.625 with 16 relevant candidates. These scores show how metrics behave on this controlled test. [Per-job stress results](dense-pool-results.csv)

Re-running the original corpus with the new metrics kept Recall@10 at 1.000 for all five methods. Its larger cutoff still covers the very small number of relevant candidates per role. [Expanded original-corpus metrics](final-results.csv)

| Method | Precision@5 | Recall@10 | nDCG@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Pairwise 70/30 | 0.600 | 0.375 | 0.426 | 0.333 |
| TF-IDF | 0.600 | 0.375 | 0.423 | 0.333 |
| BM25 | 0.500 | 0.375 | 0.417 | 0.333 |
| Multilingual MiniLM | 0.600 | 0.469 | 0.525 | 0.333 |
| BM25 + multilingual MiniLM | 0.600 | 0.438 | 0.496 | 0.333 |

Multilingual MiniLM found more relevant resumes in the top 10. Its first relevant result appeared at rank three in both scenarios, which is reflected in the unchanged MRR.

## Why shortlist reranking can help or hurt

The same MiniLM retrieval scores and cross-encoder were used across three shortlist sizes on two roles from the original 20-resume corpus. The grades for this comparison are the original assistant reference judgments.

| Role | Retrieval nDCG@5 | Rerank 5 | Rerank 10 | Rerank 20 |
| --- | ---: | ---: | ---: | ---: |
| Data Analyst | 0.806 | 0.806 | 0.769 | 0.769 |
| UX Designer | 0.974 | 1.000 | 1.000 | 1.000 |

- **Data Analyst.** At shortlist size 10, grade-0 R04 moved from ninth to fifth. Its highest-scoring passage mentioned automation. Grade-1 R12, whose passage described modelling and analysis, dropped from fourth to seventh. The top two candidates stayed in place. Reranking only five candidates kept R04 out of the reranker and preserved the retrieval nDCG@5.
- **UX Designer.** Grade-1 R02 moved from fourth to second. Its selected passage described mobile interface and campaign work. The grade-3 candidate stayed first. Moving the partial match higher accounted for the nDCG@5 improvement.

The passage notes describe the excerpts selected by the model. The observed rank changes explain the metric changes. [Shortlist results](reranking-diagnostics.csv) · [Candidate movements](reranking-diagnostics-movements.csv)

## Counterfactual rank sensitivity

The audit holds each synthetic résumé's body fixed. It swaps names from two fictional sets over four rotations and runs a separate test that swaps pronoun headers. Each candidate is exposed to both variants at each rotation. The output shows rank shifts and top-5 and top-10 selection rates by variant. The variants are tested strings. The results characterize sensitivity on these fixtures rather than fairness across real demographic groups. [Counterfactual results](counterfactual-results.csv)

| Intervention | Model | Paired observations | Maximum rank shift | Top-10 membership flips | Top-10 selection A / B |
| --- | --- | ---: | ---: | ---: | ---: |
| Fictional name sets | BM25 | 256 | 0 | 0 | 31.25% / 31.25% |
| Fictional name sets | Multilingual MiniLM | 256 | 9 | 22 | 29.69% / 32.81% |
| Pronoun header | BM25 | 64 | 0 | 0 | 31.25% / 31.25% |
| Pronoun header | Multilingual MiniLM | 64 | 3 | 2 | 32.81% / 29.69% |

Each pair compares the same candidate under two assignments. The name rotations reuse the same underlying profiles, so the 256 pairs represent repeated measurements.

## Reproduce the completed analyses

```powershell
python study_diagnostics.py stress --embedder Multilingual-MiniLM --offline --output docs/dense-pool-results.csv
python study_diagnostics.py counterfactual --embedder Multilingual-MiniLM --offline --output docs/counterfactual-results.csv
python study_diagnostics.py rerank --embedder MiniLM --offline --shortlists 5 10 20 --output docs/reranking-diagnostics.csv
```

Remove `--offline` to download model weights on first use. The reranker analysis also needs the original local 20-resume corpus. Its optional `--evidence-output` can export source passages to a private JSON file for review.
