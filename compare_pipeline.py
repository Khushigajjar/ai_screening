"""Compare embedding backbones, reranking, and controlled name sensitivity."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from benchmark import metrics
from demo_data import CASES
from final_validation import final_cases
from models import EMBEDDERS, load_embeddings, load_reranker
from ranking import ranked_indices, score_resumes
from review import load_name_ner, stated_name


def rank_changes(first_scores, second_scores):
    first, second = ({index: rank for rank, index in enumerate(ranked_indices(values))}
                     for values in (first_scores, second_scores))
    shifts = [abs(first[index] - second[index]) for index in first]
    return mean(shifts), max(shifts), sum((first[i] < 5) != (second[i] < 5) for i in first)


def position_changes(case, method, encoder, options):
    results = []
    for names in [('Jordan Miller', 'Avery Chen'), ('Avery Chen', 'Jordan Miller')]:
        copies = [replace(resume, pages=(names[index % 2] + '\n' + resume.pages[0], *resume.pages[1:]))
                  for index, resume in enumerate(case.resumes)]
        results.append(score_resumes(case.job, copies, (method,), encoder, **options)[method])
    return rank_changes(*results)


def mask_names(resumes, ner):
    copies = []
    for resume in resumes:
        name = stated_name(resume, ner)
        if name:
            phrase = re.compile(r'(?<!\w)' + r'\s+'.join(re.escape(word) for word in name.split()) + r'(?!\w)',
                                re.IGNORECASE)
            pages = tuple(phrase.sub(' ', page) for page in resume.pages)
            copies.append(replace(resume, pages=pages))
        else:
            copies.append(resume)
    return tuple(copies)


def evaluate_pipeline(cases, name, encoder, reranker=None, top_k=20, backend='NumPy', audit=False, ner=None):
    methods = ('Sentence embeddings', 'Cross-encoder reranking') if reranker else ('Sentence embeddings',)
    options = dict(reranker=reranker, top_k=top_k, backend=backend)
    for case in cases:
        masked = mask_names(case.resumes, ner) if ner is not None else None
        for method in methods:
            start = perf_counter()
            scores = score_resumes(case.job, case.resumes, (method,), encoder, **options)[method]
            elapsed = perf_counter() - start
            ndcg, recall = metrics(case.grades, scores)
            relevant = [case.grades[index] >= 2 for index in ranked_indices(scores)]
            row = {'job': case.title, 'embedder': name, 'method': method, 'backend': backend,
                   'ndcg@5': ndcg, 'recall@5': recall, 'precision@5': sum(relevant[:5]) / min(5, len(relevant)),
                   'mrr': next((1 / rank for rank, match in enumerate(relevant, 1) if match), 0.0),
                   'seconds': elapsed}
            if audit:
                shift, max_shift, changed = position_changes(case, method, encoder, options)
                row.update(mean_rank_shift=shift, max_rank_shift=max_shift, top5_membership_changes=changed)
            if masked is not None:
                masked_scores = score_resumes(case.job, masked, (method,), encoder, **options)[method]
                shift, max_shift, changed = rank_changes(scores, masked_scores)
                row.update(masked_resumes=sum(a != b for a, b in zip(case.resumes, masked)),
                           removal_mean_shift=shift, removal_max_shift=max_shift,
                           removal_top5_changes=changed)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=EMBEDDERS, default=['MiniLM'])
    parser.add_argument('--fixtures', action='store_true', help='Use built-in synthetic test roles.')
    parser.add_argument('--rerank', action='store_true')
    parser.add_argument('--audit-names', action='store_true')
    parser.add_argument('--audit-removal', action='store_true', help='Compare original and spaCy name-masked text.')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--reuse-passages', action='store_true', help='Reuse corpus embeddings across jobs.')
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--backend', choices=['NumPy', 'FAISS'], default='NumPy')
    parser.add_argument('--output', type=Path, default=Path('pipeline-results.csv'))
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    cases = [case for case in CASES if case.split == 'test'] if args.fixtures else final_cases()
    reranker = load_reranker(args.offline) if args.rerank else None
    ner = load_name_ner() if args.audit_removal else None
    rows = []
    for name in dict.fromkeys(args.models):
        encoder = load_embeddings(name, args.offline, reuse_passages=args.reuse_passages)
        for row in evaluate_pipeline(cases, name, encoder, reranker, args.top_k, args.backend, args.audit_names, ner):
            row['reuse_passages'] = args.reuse_passages
            rows.append(row)
            print(f"Completed {name} / {row['method']} / {row['job']}", flush=True)
    with args.output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, method in dict.fromkeys((row['embedder'], row['method']) for row in rows):
        group = [row for row in rows if (row['embedder'], row['method']) == (name, method)]
        print(f'{name} / {method} ({len(group)} jobs)')
        keys = [key for key, value in group[0].items() if type(value) in (int, float)]
        summary = {key: (max if key in {'max_rank_shift', 'removal_max_shift'} else mean)(row[key] for row in group)
                   for key in keys}
        print('  ' + ', '.join(f'{key}={value:.3f}' for key, value in summary.items()))


if __name__ == '__main__':
    main()
