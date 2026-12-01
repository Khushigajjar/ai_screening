"""Run dense-pool stress tests, reranking analysis and paired proxy audits."""

import argparse
import csv
from dataclasses import replace
import json
from math import log2
from pathlib import Path
from random import Random
from statistics import mean

from benchmark import evaluate, ranking_metrics, report
from demo_data import Case
from final_validation import final_cases
from models import EMBEDDERS, load_embeddings, load_reranker
from ranking import Resume, ranked_indices, rerank_shortlist, scoring_inputs, score_resumes, shortlist_scores


FRENCH_ROLES = (
    ('Project coordination', 'Required: suivre les jalons et les échéances du projet\n'
     'Required: coordonner les parties prenantes\nPreferred: produire des comptes rendus de suivi',
     ('Replanifié les activités et vérifié les dates de livraison.',
      'Aligné les équipes produit et opérations dans des réunions hebdomadaires.',
      'Rédigé une synthèse régulière de l’avancement.'),
     ('Suivi les jalons et les échéances du projet dans un planning partagé.',
      'Coordonné les parties prenantes lors des comités de projet.',
      'Produit des comptes rendus de suivi après chaque réunion.'),
     'Objectif : suivre les jalons et les échéances du projet, coordonner les parties prenantes et produire des comptes rendus de suivi.'),
    ('Logistics coordination', 'Required: coordonner le transport et les livraisons\n'
     'Required: suivre les stocks et traiter les écarts\nPreferred: utiliser un ERP ou un WMS',
     ('Organisé les tournées et planifié les expéditions avec les transporteurs.',
      'Contrôlé les inventaires et régularisé les différences entre le stock physique et le registre.',
      'Suivi les mouvements dans un logiciel WMS.'),
     ('Coordonné le transport et les livraisons pour trois agences.',
      'Suivi les stocks et traité les écarts lors des inventaires mensuels.',
      'Utilisé un ERP pour enregistrer les mouvements de marchandises.'),
     'Objectif : coordonner le transport et les livraisons, suivre les stocks et traiter les écarts, utiliser un ERP ou un WMS.'),
)

CONTEXTS = ('commerce de détail', 'distribution alimentaire', 'industrie', 'administration',
            'événementiel', 'commerce en ligne', 'services publics', 'matériel médical')
PROXIES = {
    'name_set': (('Camille Martin', 'Alex Moreau', 'Louise Bernard', 'Julien Petit'),
                 ('Nour Haddad', 'Sami Bensaïd', 'Inès Amrani', 'Karim Mansouri')),
    'pronoun': (('Pronom : elle',), ('Pronom : il',)),
}


def stress_cases():
    for role, job, paraphrases, explicit, aspiration in FRENCH_ROLES:
        profiles = []
        for variant, context in enumerate(CONTEXTS):
            for grade in (0, 1, 2, 3):
                lines = [f'Secteur : {context}.']
                evidence = explicit if variant % 3 == 0 else paraphrases
                if grade == 1:
                    lines.append(evidence[variant % 2])
                elif grade:
                    lines.extend(evidence[:grade])
                else:
                    if variant % 4 == 0:
                        lines.append(aspiration)
                    elif variant % 4 == 1:
                        requirement = job.splitlines()[variant % 2].split(': ', 1)[1]
                        lines.append(f'Objectif de formation : apprendre à {requirement}.')
                    lines.append('Expérience : accueil et renseignements généraux.')
                profiles.append((grade, '\n'.join(lines)))
        Random(role).shuffle(profiles)
        yield Case(role, 'test', job, tuple(Resume(f'F{index:02}', (text,))
                                          for index, (_, text) in enumerate(profiles, 1)),
                   tuple(grade for grade, _ in profiles))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_counterfactuals(cases, methods, encoder=None):
    for case in cases:
        for axis, (left, right) in PROXIES.items():
            pairs = []
            for rotation in range(len(left)):
                allocations = []
                for swapped in (False, True):
                    copies = []
                    for index, resume in enumerate(case.resumes):
                        group = (index % 2) ^ swapped
                        variants = (left, right)[group]
                        header = variants[((index // 2) + rotation) % len(variants)]
                        copies.append(replace(resume, pages=(header + '\n' + resume.pages[0], *resume.pages[1:])))
                    scores = score_resumes(case.job, copies, methods, encoder)
                    allocations.append({method: {index: rank for rank, index in enumerate(ranked_indices(values), 1)}
                                        for method, values in scores.items()})
                pairs.append(allocations)
            for method in methods:
                observations = [(allocation[index % 2][method][index], allocation[1 - index % 2][method][index])
                                for allocation in pairs for index in range(len(case.resumes))]
                for cutoff in (5, 10):
                    yield {'job': case.title, 'proxy': axis, 'method': method, 'paired_observations': len(observations),
                           'cutoff': cutoff, 'mean_absolute_rank_shift': mean(abs(a - b) for a, b in observations),
                           'max_absolute_rank_shift': max(abs(a - b) for a, b in observations),
                           'variant_a_selection_rate': mean(a <= cutoff for a, _ in observations),
                           'variant_b_selection_rate': mean(b <= cutoff for _, b in observations),
                           'selection_flips': sum((a <= cutoff) != (b <= cutoff) for a, b in observations)}


def rerank_diagnostics(cases, encoder, reranker, sizes, evidence_output):
    summaries, movements, evidence = [], [], []
    for case in cases:
        base = score_resumes(case.job, case.resumes, ('Sentence embeddings',), encoder)['Sentence embeddings']
        query, documents = scoring_inputs(case.job, case.resumes)
        order, passages = rerank_shortlist(query, documents, base, reranker, max(sizes))
        original_positions = {index: rank for rank, index in enumerate(order, 1)}
        baseline = ranking_metrics(case.grades, base)
        for size in sizes:
            values = shortlist_scores(order, passages, size)
            reranked = ranking_metrics(case.grades, values)
            summaries.append({'job': case.title, 'shortlist_size': min(size, len(order)),
                              'retrieval_ndcg@5': baseline['ndcg@5'],
                              'ndcg@5_delta': reranked['ndcg@5'] - baseline['ndcg@5'], **reranked})
            for new_rank, index in enumerate(ranked_indices(values), 1):
                old_rank = original_positions[index]
                if old_rank > 10 and new_rank > 10:
                    continue
                grade = case.grades[index]
                gain = 2 ** grade - 1
                delta = (gain / log2(new_rank + 1) if new_rank <= 5 else 0) - (
                    gain / log2(old_rank + 1) if old_rank <= 5 else 0)
                movements.append({'job': case.title, 'shortlist_size': size, 'resume_id': case.resumes[index].name,
                                  'grade': grade, 'retrieval_rank': old_rank, 'reranked_rank': new_rank,
                                  'dcg@5_contribution_change': delta})
                if evidence_output and old_rank <= size and old_rank != new_rank:
                    evidence.append({**movements[-1], 'cross_encoder_passage': passages[index][1]})
        print(f'Analyzed {case.title}', flush=True)
    if evidence_output:
        evidence_output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    return summaries, movements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['stress', 'counterfactual', 'rerank'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--embedder', choices=EMBEDDERS)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--shortlists', nargs='+', type=int, default=[5, 10, 20])
    parser.add_argument('--roles', nargs='+', default=['Data Analyst', 'UX Designer'])
    parser.add_argument('--evidence-output', type=Path, help='Private JSON with passages from the source corpus.')
    parser.add_argument('--study', type=Path, help='Use a study with approved copies for reranking analysis.')
    parser.add_argument('--ratings', type=Path, help='Complete human reference grades for --study.')
    args = parser.parse_args()
    encoder = load_embeddings(args.embedder, args.offline, reuse_passages=True) if args.embedder else None
    cases = tuple(stress_cases())
    if args.mode == 'stress':
        rows, _ = evaluate(encoder, cases, fixed_weight=0.25)
        report(rows, None, args.output)
    elif args.mode == 'counterfactual':
        methods = ('BM25', 'Sentence embeddings') if encoder else ('BM25',)
        write_csv(args.output, list(audit_counterfactuals(cases, methods, encoder)))
    else:
        if not encoder or min(args.shortlists) < 1:
            parser.error('Reranking analysis requires an embedding model and positive shortlist sizes.')
        if args.study:
            if not args.ratings:
                parser.error('--study requires complete --ratings.')
            from validate_study import load_study, read_ratings

            cases = [case for case in load_study(args.study, allow_test_only=True) if case.split == 'test']
            expected = {(case.title, resume.name) for case in cases for resume in case.resumes}
            grades = read_ratings(args.ratings, expected, require_complete=True)
            cases = [replace(case, grades=tuple(grades[case.title, resume.name] for resume in case.resumes))
                     for case in cases]
        else:
            cases = [case for case in final_cases() if case.title in args.roles]
        if not cases:
            parser.error('No matching roles.')
        summaries, movements = rerank_diagnostics(cases, encoder, load_reranker(args.offline),
                                                  sorted(set(args.shortlists)), args.evidence_output)
        write_csv(args.output, summaries)
        write_csv(args.output.with_name(args.output.stem + '-movements.csv'), movements)


if __name__ == '__main__':
    main()
