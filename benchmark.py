"""Compare ranking methods on the same synthetic candidate pools."""

import argparse
import csv
from math import log2
from pathlib import Path
from statistics import mean

from demo_data import CASES
from ranking import (LEXICAL_METHODS, MODEL_NAME, MODEL_REVISION, hybrid_scores, ranked_indices,
                     score_resumes)


def metrics(grades, scores, k=5):
    ranked = [grades[index] for index in ranked_indices(scores)[:k]]
    ideal = sorted(grades, reverse=True)[:k]

    def gain(values):
        return sum((2 ** grade - 1) / log2(rank + 2) for rank, grade in enumerate(values))

    ideal_gain = gain(ideal)
    relevant = sum(grade >= 2 for grade in grades)
    return (gain(ranked) / ideal_gain if ideal_gain else 0.0,
            sum(grade >= 2 for grade in ranked) / relevant if relevant else 0.0)


def evaluate(encoder=None, cases=CASES, fixed_weight=None):
    methods = LEXICAL_METHODS + (('Sentence embeddings',) if encoder is not None else ())
    runs = [(case, score_resumes(case.job, case.resumes, methods, encoder)) for case in cases]
    weight = fixed_weight if encoder is not None else None
    if encoder is not None and weight is None:
        development = [(case, scores) for case, scores in runs if case.split == 'development']
        weight = max((0.5, 0.25, 0.75), key=lambda value: mean(
            metrics(case.grades, hybrid_scores(scores['BM25'], scores['Sentence embeddings'], value))[0]
            for case, scores in development))

    rows = []
    for case, scores in runs:
        if weight is not None:
            scores['Hybrid'] = hybrid_scores(scores['BM25'], scores['Sentence embeddings'], weight)
        for method, values in scores.items():
            ndcg, recall = metrics(case.grades, values)
            shortlist = ranked_indices(values)[:5]
            rows.append({'split': case.split, 'job': case.title, 'method': method,
                         'ndcg@5': ndcg, 'recall@5': recall,
                         'top5_candidates': ' | '.join(case.resumes[i].name for i in shortlist),
                         'top5_grades': ' | '.join(str(case.grades[i]) for i in shortlist)})
    return rows, weight


def load_encoder(offline):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, local_files_only=offline)


def report(rows, weight, output):
    if weight is not None:
        print(f'Hybrid BM25 weight selected on development jobs: {weight:.2f}')
    print(f'{"Method":<26} {"nDCG@5":>8} {"Recall@5":>9}')
    for method in dict.fromkeys(row['method'] for row in rows):
        results = [row for row in rows if row['split'] == 'test' and row['method'] == method]
        ndcg = mean(row['ndcg@5'] for row in results)
        recall = mean(row['recall@5'] for row in results)
        print(f'{method:<26} {ndcg:8.3f} {recall:9.3f}')
    if output:
        with output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic', action='store_true', help='Include MiniLM and the tuned hybrid.')
    parser.add_argument('--offline', action='store_true', help='Load only a locally cached MiniLM model.')
    parser.add_argument('--output', type=Path, help='Write per-job metrics to a CSV file.')
    args = parser.parse_args()
    encoder = load_encoder(args.offline) if args.semantic else None
    rows, weight = evaluate(encoder)
    report(rows, weight, args.output)


if __name__ == '__main__':
    main()
