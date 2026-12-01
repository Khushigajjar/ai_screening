"""Regression checks for batch ingestion, ranking, and the demo workflow."""

from io import BytesIO
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from zipfile import ZipFile

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from benchmark import evaluate, metrics, ranking_metrics
from compare_pipeline import mask_names, rank_changes
from final_validation import bundled_corpus_available
from ingestion import read_document, read_upload
from models import RetrievalEncoder
from ranking import Resume, ranked_indices, redact_contacts, rerank_scores, resume_evidence, score_resumes
from review import resume_profile, stated_experience, stated_name
from prepare_french_study import redact_page
from study_diagnostics import audit_counterfactuals, stress_cases
from validate_study import agreement, export_reviewer_packets, load_study, prepare, read_ratings


def example_pdf(with_text=True, text=b'Built machine learning systems.'):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    if with_text:
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({
            NameObject('/F1'): DictionaryObject({
                NameObject('/Type'): NameObject('/Font'),
                NameObject('/Subtype'): NameObject('/Type1'),
                NameObject('/BaseFont'): NameObject('/Helvetica'),
            }),
        })})
        content = DecodedStreamObject()
        content.set_data(b'BT /F1 12 Tf 20 250 Td (' + text + b') Tj ET')
        page.replace_contents(content)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class ProjectTests(unittest.TestCase):
    def test_blinded_packet_requires_approval_and_separates_assignments(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            drafts = folder / 'redaction-drafts'
            drafts.mkdir()
            for candidate in ('R1', 'R2'):
                (drafts / f'{candidate}.json').write_text(json.dumps([f'Approved test copy {candidate}']),
                                                         encoding='utf-8')
            requirements = 'Required: SQL\nPreferred: Python'
            (folder / 'jobs.json').write_text(json.dumps([{'job_id': 'J1', 'split': 'test',
                                                          'requirements': requirements,
                                                          'resume_ids': ['R1', 'R2']}]), encoding='utf-8')
            checklist = folder / 'redaction-check.csv'
            checklist.write_text('resume_id,approved\nR1,yes\nR2,\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Redaction review is pending'):
                load_study(folder, allow_test_only=True)
            checklist.write_text('resume_id,approved\nR1,yes\nR2,yes\n', encoding='utf-8')
            (folder / 'primary-blank.csv').write_text('job_id,resume_id,grade\nJ1,R1,\nJ1,R2,\n', encoding='utf-8')
            (folder / 'secondary-blank.csv').write_text('job_id,resume_id,grade\nJ1,R2,\n', encoding='utf-8')
            (folder / 'reviewer-job-profiles.json').write_text('[]', encoding='utf-8')
            packet = folder / 'packets'
            export_reviewer_packets(folder, packet, load_study(folder, allow_test_only=True))
            self.assertTrue((packet / 'primary/resumes/R1.txt').is_file())
            self.assertFalse((packet / 'secondary/resumes/R1.txt').exists())
            self.assertIn('--- Page 1 ---', (packet / 'secondary/resumes/R2.txt').read_text(encoding='utf-8'))
            labels = {('J1', 'R1'): 0, ('J1', 'R2'): 3}
            self.assertEqual(agreement(labels, labels)[0]['linear_weighted_kappa'], 1.0)
    def test_dense_metrics_and_french_tokens(self):
        summary = ranking_metrics([2] * 16 + [0] * 4, list(range(20, 0, -1)))
        self.assertEqual(summary['relevant_candidates'], 16)
        self.assertEqual(summary['recall@10'], 0.625)
        self.assertEqual(summary['precision@5'], 1.0)
        from ranking import tokens

        self.assertIn('échéances', tokens('suivre les échéances'))

    def test_french_jpg_ocr_adapter(self):
        from PIL import Image

        image = BytesIO()
        Image.new('RGB', (40, 30), 'white').save(image, format='JPEG')

        def verify_ocr(rendered, lang, timeout):
            self.assertEqual((rendered.size, lang), ((40, 30), 'fra+eng'))
            return 'Suivi des livraisons.'

        with patch.dict('sys.modules', {'pytesseract': SimpleNamespace(image_to_string=verify_ocr)}):
            resume = read_document('candidate.jpg', image.getvalue(), ocr=True, ocr_language='fra+eng')
        self.assertEqual(resume.pages, ('Suivi des livraisons.',))

    def test_redaction_and_balanced_proxy_audit(self):
        source = 'Exemple Nom\nAdresse : 15 rue Test\nExemple Nom a coordonné les livraisons.'
        scrubbed = redact_page(source, 'Exemple Nom')
        self.assertNotIn('Exemple Nom', scrubbed)
        self.assertNotIn('rue Test', scrubbed)
        self.assertIn('coordonné les livraisons', scrubbed)
        self.assertIn('[NOM MASQUÉ]', redact_page('Exemple, Nôm', 'Exémple Nom'))
        rows = list(audit_counterfactuals(tuple(stress_cases()), ('BM25',)))
        self.assertEqual(len(rows), 8)
        names = [row for row in rows if row['proxy'] == 'name_set']
        self.assertTrue(all(row['paired_observations'] == 128 for row in names))
    def test_name_masking_preserves_candidate_and_experience(self):
        resume = Resume('R01', ('Name: Sample Candidate\nExperience: SQL', 'Sample   Candidate wrote reports.'))
        masked, = mask_names((resume,), None)
        self.assertEqual(masked.name, resume.name)
        self.assertIn('Experience: SQL', masked.pages[0])
        self.assertNotIn('Candidate', ' '.join(masked.pages))
        self.assertEqual(rank_changes([0.6, 0.3], [0.2, 0.7]), (1, 1, 0))
    def test_embedding_model_prefixes(self):
        class CaptureEncoder:
            def encode(self, texts, **kwargs):
                return texts

        self.assertEqual(RetrievalEncoder(CaptureEncoder(), 'E5').encode(['Job', 'Resume']),
                         ['query: Job', 'passage: Resume'])
        bge = RetrievalEncoder(CaptureEncoder(), 'BGE').encode(['Job', 'Resume'])
        self.assertTrue(bge[0].endswith('passages: Job'))
        self.assertEqual(bge[1], 'Resume')

    def test_benchmark_passage_reuse_keeps_query_and_corpus_rows_separate(self):
        class CaptureEncoder:
            calls = []

            def encode(self, texts, **kwargs):
                self.calls.append(tuple(texts))
                return np.asarray([[len(text)] for text in texts])

        model = CaptureEncoder()
        encoder = RetrievalEncoder(model, 'MiniLM', reuse_passages=True)
        self.assertEqual(encoder.encode(['A', 'resume']).ravel().tolist(), [1, 6])
        self.assertEqual(encoder.encode(['Longer', 'resume']).ravel().tolist(), [6, 6])
        self.assertEqual(model.calls, [('resume',), ('A',), ('Longer',)])
    def test_rerank_preserves_retrieval_tail(self):
        class FixtureCrossEncoder:
            def predict(self, pairs, **kwargs):
                self.pairs = pairs
                return np.array([0.1, 0.9])

        model = FixtureCrossEncoder()
        scores = rerank_scores('Python', ['First resume', 'Second resume', 'Third resume', 'Fourth resume'],
                               [0.8, 0.9, 0.5, 0.6], model, 2)
        self.assertEqual(model.pairs, [('Python', 'Second resume'), ('Python', 'First resume')])
        self.assertEqual(ranked_indices(scores), [0, 1, 3, 2])

    def test_structured_profile_preserves_page(self):
        resume = Resume('Candidate', ('Name: Sample Candidate\nSkills: SQL\nExperience\n3 years of experience',
                                      'Education\nComputer Science'))
        self.assertEqual(stated_name(resume), 'Sample Candidate')
        self.assertEqual(stated_experience(resume), [(1, '3 years of experience')])
        self.assertEqual(resume_profile(resume)['Education'], [{'page': 2, 'text': 'Computer Science'}])
    def test_pdf_and_best_effort_zip(self):
        pdf = example_pdf()
        resumes, errors = read_upload('candidate.PDF', pdf)
        self.assertFalse(errors)
        self.assertIn('machine learning', resumes[0].pages[0])
        buffer = BytesIO()
        with ZipFile(buffer, 'w') as archive:
            archive.writestr('nested/candidate.PDF', pdf)
            archive.writestr('scan.pdf', example_pdf(with_text=False))
            archive.writestr('broken.pdf', b'not a PDF')
        resumes, errors = read_upload('batch.ZIP', buffer.getvalue())
        self.assertEqual([resume.name for resume in resumes], ['nested/candidate.PDF'])
        self.assertEqual([name for name, _ in errors], ['scan.pdf', 'broken.pdf'])
        self.assertIn('No readable text', errors[0][1])
        self.assertTrue(read_upload('broken.zip', b'invalid ZIP')[1])

    def test_evidence_uses_phrase_and_one_based_page(self):
        resume = Resume('Candidate', ('Experience', 'Built machine\nlearning systems.'))
        evidence = resume_evidence('Required: machine learning\nPreferred: Rust', resume)
        self.assertEqual((evidence[0].priority, evidence[0].status, evidence[0].page),
                         ('Required', 'Phrase match', 2))
        self.assertEqual(evidence[1].status, 'No evidence found')
        self.assertEqual(redact_contacts('2020-2024\na@example.test\n415-555-0123').split(), ['2020-2024'])

    def test_lexical_methods_and_metrics(self):
        resumes = (Resume('Relevant', ('Writes SQL queries',)), Resume('Other', ('Repairs bicycles',)))
        methods = ('Pairwise 70/30 baseline', 'TF-IDF', 'BM25')
        scores = score_resumes('Required: SQL queries', resumes, methods)
        self.assertTrue(all(values[0] > values[1] for values in scores.values()))
        self.assertEqual(metrics((3, 2, 0), (3, 2, 0)), (1.0, 1.0))
        rows, weight = evaluate()
        self.assertIsNone(weight)
        self.assertEqual(len(rows), 36)

    @unittest.skipUnless(bundled_corpus_available(), 'Original validation corpus is local-only.')
    def test_streamlit_demo(self):
        app = AppTest.from_file('app.py', default_timeout=45).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 20)
        app.selectbox[-1].select_index(1).run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.text), 3)
        app.selectbox[0].select('UX Designer').run()
        app.button[0].click().run()
        self.assertIn('UX Designer', app.subheader[0].value)

    def test_streamlit_without_local_corpus(self):
        with patch('final_validation.bundled_corpus_available', return_value=False):
            app = AppTest.from_file('app.py', default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('file_uploader')), 1)
        self.assertFalse(app.radio)

    def test_blind_ratings_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / 'resumes').mkdir()
            manifest = []
            for index, split in enumerate(('development', 'test')):
                ids = [f'R{2 * index}', f'R{2 * index + 1}']
                for resume_id in ids:
                    (folder / 'resumes' / f'{resume_id}.pdf').write_bytes(example_pdf(text=resume_id.encode()))
                manifest.append({'job_id': f'J{index}', 'split': split, 'resume_ids': ids,
                                 'requirements': 'Required: SQL\nPreferred: Python'})
            jobs = folder / 'jobs.json'
            jobs.write_text(json.dumps(manifest), encoding='utf-8')
            cases = load_study(folder)
            ratings_file = folder / 'ratings.csv'
            prepare(cases, ratings_file)
            expected = {(case.title, resume.name) for case in cases for resume in case.resumes}
            with self.assertRaisesRegex(ValueError, 'required ratings are missing'):
                read_ratings(ratings_file, expected, require_complete=True)
            with ratings_file.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['job_id', 'resume_id', 'grade'])
                writer.writerows((*pair, '2') for pair in sorted(expected))
            self.assertEqual(read_ratings(ratings_file, expected, require_complete=True),
                             dict.fromkeys(expected, 2))
            manifest[1]['resume_ids'][0] = 'R0'
            jobs.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'appears across splits'):
                load_study(folder)


if __name__ == '__main__':
    unittest.main()
