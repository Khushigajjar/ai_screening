"""Optional local models. Candidate text stays in the Python process."""

from pathlib import Path

import numpy as np

from ranking import MODEL_NAME, MODEL_REVISION


EMBEDDERS = {'MiniLM': MODEL_NAME, 'BGE': 'BAAI/bge-base-en-v1.5', 'E5': 'intfloat/e5-base-v2'}
EMBEDDERS['Multilingual-MiniLM'] = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
EMBEDDER_REVISIONS = {'MiniLM': MODEL_REVISION, 'BGE': 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
                      'E5': 'f52bf8ec8c7124536f0efb74aca902b2995e5bcd'}
EMBEDDER_REVISIONS['Multilingual-MiniLM'] = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
RERANKER = 'cross-encoder/ms-marco-MiniLM-L6-v2'
RERANKER_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
REVIEW_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVIEW_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


class RetrievalEncoder:
    def __init__(self, encoder, name, reuse_passages=False):
        self.encoder = encoder
        self.name = name
        self.reuse_passages = reuse_passages
        self.cached_key = None
        self.cached_vectors = None

    def encode(self, texts, **options):
        query, *passages = texts
        if self.name == 'E5':
            texts = ['query: ' + query, *('passage: ' + passage for passage in passages)]
        elif self.name == 'BGE':
            texts = ['Represent this sentence for searching relevant passages: ' + query, *passages]
        if self.reuse_passages:
            key = tuple(texts[1:]), tuple(sorted(options.items()))
            if self.cached_key != key:
                self.cached_vectors = self.encoder.encode(texts[1:], **options)
                self.cached_key = key
            query_vector = self.encoder.encode(texts[:1], **options)
            return np.concatenate((query_vector, self.cached_vectors))
        return self.encoder.encode(texts, **options)


def load_embeddings(name='MiniLM', offline=False, reuse_passages=False):
    from sentence_transformers import SentenceTransformer

    local = Path(__file__).parent / '.models' / name.lower()
    source = str(local) if name != 'MiniLM' and (local / 'model.safetensors').is_file() else EMBEDDERS[name]
    model = SentenceTransformer(source, revision=EMBEDDER_REVISIONS[name], local_files_only=offline)
    return RetrievalEncoder(model, name, reuse_passages)


def load_reranker(offline=False):
    from sentence_transformers import CrossEncoder

    local = Path(__file__).parent / '.models' / 'reranker'
    source = str(local) if (local / 'model.safetensors').is_file() else RERANKER
    return CrossEncoder(source, revision=RERANKER_REVISION, max_length=512, local_files_only=offline)
