"""Streamlit interface for resume ranking and evidence review."""

import json

import streamlit as st

from final_validation import FINAL_LEXICAL_WEIGHT, bundled_corpus_available, final_cases
from ingestion import MAX_BATCH_BYTES, MAX_PDFS, read_upload
from models import EMBEDDERS, load_embeddings, load_reranker
from review import (load_name_ner, load_reviewer, resume_profile, review_candidate, review_report,
                    stated_experience, stated_name)
from ranking import (LEXICAL_METHODS, SEMANTIC_METHODS, add_semantic_leads, ranked_indices,
                     resume_evidence, score_resumes, tokens)


@st.cache_data(show_spinner=False)
def load_demo_cases():
    return {case.title: case for case in final_cases()}


cached_embeddings = st.cache_resource(show_spinner=False)(load_embeddings)
cached_reranker = st.cache_resource(show_spinner=False)(load_reranker)
cached_reviewer = st.cache_resource(show_spinner=False)(load_reviewer)
cached_name_ner = st.cache_resource(show_spinner=False)(load_name_ner)


def main():
    st.set_page_config(page_title='Resume Ranking Lab', layout='wide')
    st.title('Resume Ranking Lab')
    modes = ['Bundled resume benchmark', 'Upload resumes'] if bundled_corpus_available() else ['Upload resumes']
    mode = st.radio('Candidate source', modes, horizontal=True) if len(modes) > 1 else modes[0]
    case = None
    uploads = []
    if mode == 'Bundled resume benchmark':
        try:
            demos = load_demo_cases()
        except (OSError, ValueError, ImportError):
            st.error('The bundled benchmark could not be loaded. See the README for setup.')
            return
        case = demos[st.selectbox('Demo role', list(demos))]

    with st.expander('Model settings'):
        embedder = st.selectbox('Embedding model', list(EMBEDDERS))
        backend = st.selectbox('Vector search', ['NumPy', 'FAISS'])
        top_k = st.number_input('Cross-encoder shortlist size', 1, 100, 20)
        offline = st.checkbox('Use cached model files only')

    with st.form('rank'):
        job = st.text_area('Job requirements', value=case.job if case else '', height=150,
                           key=f'job-{case.title}' if case else 'job-upload',
                           help='Use one requirement per line. Prefix priorities with Required: or Preferred:.')
        if case is None:
            uploads = st.file_uploader('PDFs, JPGs or ZIP archives', type=['pdf', 'jpg', 'jpeg', 'zip'],
                                       accept_multiple_files=True)
            ocr = st.checkbox('Run OCR on images and pages with little extractable text')
            ocr_language = st.selectbox('OCR language', ['eng', 'fra', 'fra+eng'],
                                        format_func={'eng': 'English', 'fra': 'French',
                                                     'fra+eng': 'French and English'}.get)
        method = st.selectbox('Ranking method', LEXICAL_METHODS + SEMANTIC_METHODS, index=2)
        submitted = st.form_submit_button('Rank candidates', type='primary')

    if submitted:
        st.session_state.pop('ranking_result', None)
        st.session_state.pop('candidate_review', None)
        if not tokens(job):
            st.error('Enter at least one job requirement.')
            return
        if case is not None:
            resumes, errors = case.resumes, []
            source = case.title
        elif uploads:
            if len(uploads) > MAX_PDFS or sum(upload.size for upload in uploads) > MAX_BATCH_BYTES:
                st.error('The upload batch exceeds 100 files or 50 MB.')
                return
            resumes, errors = [], []
            try:
                for upload in uploads:
                    batch, issues = read_upload(upload.name, upload.getvalue(), ocr=ocr, ocr_language=ocr_language)
                    resumes.extend(batch)
                    errors.extend(issues)
                    if len(resumes) > MAX_PDFS:
                        st.error('The upload batch contains more than 100 readable resumes.')
                        return
            except ImportError:
                st.error('Install the project requirements to enable PDF uploads.')
                return
            source = uploads[0].name if len(uploads) == 1 else f'{len(uploads)} uploaded files'
        else:
            st.error('Upload a PDF, JPG or ZIP first.')
            return

        if not resumes:
            for name, message in errors:
                st.warning(f'{name}: {message}')
            st.error('No readable resumes to rank.')
            return

        try:
            with st.spinner('Loading models and ranking candidates...'):
                encoder = cached_embeddings(embedder, offline) if method in SEMANTIC_METHODS else None
                reranker = cached_reranker(offline) if method == 'Cross-encoder reranking' else None
                scores = score_resumes(job, resumes, (method,), encoder, FINAL_LEXICAL_WEIGHT,
                                       reranker=reranker, top_k=top_k, backend=backend)[method]
        except (ImportError, OSError, RuntimeError, ValueError):
            st.error('Ranking could not run with these settings. Check the optional model and FAISS setup in the README.')
            return
        if method in SEMANTIC_METHODS:
            settings = f'{embedder}, {backend}'
            if reranker is not None:
                settings += f', top {min(top_k, len(resumes))}'
            method = f'{method} ({settings})'
        grades = case.grades if case is not None and job == case.job else None
        st.session_state['ranking_result'] = (mode, source, job, method, resumes, scores, grades, errors)

    result = st.session_state.get('ranking_result')
    if result is None:
        return
    result_mode, source, job, method, resumes, scores, grades, errors = result
    if result_mode != mode or (case is not None and source != case.title):
        return
    st.subheader(f'Ranking for {source}')
    st.caption(f'{method} ranked {len(resumes)} resumes.')
    for name, message in errors:
        st.warning(f'{name}: {message}')
    order = ranked_indices(scores)
    rows = []
    for rank, index in enumerate(order, start=1):
        row = {'Rank': rank, 'Resume': resumes[index].name}
        if not method.startswith('Cross-encoder reranking'):
            row['Score'] = float(scores[index])
        if grades is not None:
            row['Reference relevance (0-3)'] = grades[index]
        rows.append(row)
    st.dataframe(rows, hide_index=True, column_config={'Score': st.column_config.NumberColumn(format='%.4f')})

    st.subheader('Requirement evidence')
    options = {f'{rank}. {resumes[index].name}': index for rank, index in enumerate(order, start=1)}
    selected = st.selectbox('Resume to review', list(options))
    st.caption('Review each source quote for context, including negation or statements of interest.')
    resume = resumes[options[selected]]
    evidence = resume_evidence(job, resume)
    semantic_leads = st.toggle('Show semantic leads for requirements without wording matches')
    if semantic_leads:
        try:
            evidence = add_semantic_leads(evidence, resume, cached_embeddings(embedder, offline))
        except (ImportError, OSError, RuntimeError, ValueError):
            st.warning('Semantic leads could not be loaded. The wording-based results are shown below.')
    for item in evidence:
        st.markdown(f'**{item.priority} | {item.status}**')
        st.text(item.requirement)
        if item.page is not None:
            st.caption(f'Page {item.page}')
            st.text(item.quote)
    with st.expander('Extracted resume sections'):
        name = stated_name(resume)
        if not name and st.checkbox('Look for a candidate name with spaCy'):
            try:
                name = stated_name(resume, cached_name_ner())
            except (ImportError, OSError):
                st.warning('Install the English spaCy model to use header name extraction.')
        if name:
            st.caption('Candidate name found in header')
            st.text(name)
        profile = resume_profile(resume)
        if not profile:
            st.caption('No recognized section headings were found.')
        for heading, excerpts in profile.items():
            st.markdown(f'**{heading}**')
            for excerpt in excerpts:
                st.caption(f'Page {excerpt["page"]}')
                st.text(excerpt['text'])
        for page, claim in stated_experience(resume):
            st.caption(f'Stated experience claim on page {page}')
            st.text(claim)
    review_key = (mode, source, options[selected], tuple(evidence))
    if st.button('Review excerpts with local Qwen'):
        st.session_state.pop('candidate_review', None)
        try:
            with st.spinner('Reviewing requirement excerpts...'):
                review = review_candidate(cached_reviewer(offline), evidence)
        except (ImportError, OSError, RuntimeError, ValueError):
            st.warning('Qwen did not produce a valid structured review. Use the source excerpts above.')
        else:
            if review:
                st.session_state['candidate_review'] = (review_key, review)
            else:
                st.info('No excerpts to review.')
    saved = st.session_state.get('candidate_review')
    if saved and saved[0] == review_key:
        st.dataframe(saved[1], hide_index=True)
        report = review_report(resume, saved[1])
        st.download_button('Download evidence review', json.dumps(report, ensure_ascii=False, indent=2),
                           file_name='candidate-review.json', mime='application/json')


if __name__ == '__main__':
    main()
