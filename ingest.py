"""
ingest.py — documento -> chunks -> embeddings (EmbeddingGemma) -> Qdrant.

Roda uma vez por documento, sem nocao de "sessao" ou "estudante".

Pode ser rodado de novo no MESMO arquivo sem duplicar nada:
  1. antes de gravar, apaga do Qdrant os trechos antigos daquele arquivo
     (mesma escola + mesmo nome de arquivo). Isso tambem remove trechos
     "orfaos" quando o edital muda e passa a ter menos trechos;
  2. cada trecho recebe um ID calculado do seu conteudo de origem
     (escola + arquivo + posicao), em vez de um ID aleatorio.

Pre-requisito: Qdrant rodando (via Docker):
  docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

Uso:
  python ingest.py --file edital_2026.pdf --school_id 042 \
      --school_name "Escola Estadual Joao Pessoa" \
      --document_type entrance_exam --academic_year 2026

ATENCAO: se voce ja tinha documentos ingeridos ANTES de embeddings.py
(sem prefixos), reingira todos. Vetores com e sem prefixo nao combinam.
"""

import argparse
import os
import uuid

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

from embeddings import get_embeddings

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "school_documents"
EMBEDDING_DIMENSIONS = 768

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


def load_document(file_path: str):
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def chunk_document(raw_docs, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(raw_docs)


def attach_metadata(chunks, school_id, school_name, document_type, academic_year, source_file):
    for chunk in chunks:
        chunk.metadata.update({
            "school_id": school_id,
            "school_name": school_name,
            "document_type": document_type,
            "academic_year": academic_year,
            "source_file": source_file,
        })
    return chunks


def make_chunk_ids(chunks, school_id, source_file):
    """ID deterministico por trecho: mesma escola + mesmo arquivo + mesma
    posicao => mesmo ID. uuid5 gera um UUID valido a partir de um texto,
    que e o formato de ID que o Qdrant aceita."""
    return [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{school_id}|{source_file}|{i}"))
        for i in range(len(chunks))
    ]


def ensure_collection_exists(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIMENSIONS, distance=Distance.COSINE),
        )
        print(f"Colecao '{COLLECTION_NAME}' criada no Qdrant.")


def delete_previous_version(client: QdrantClient, school_id: str, source_file: str):
    """Remove os trechos de uma ingestao anterior do mesmo arquivo."""
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(key="metadata.school_id",
                                      match=models.MatchValue(value=school_id)),
                models.FieldCondition(key="metadata.source_file",
                                      match=models.MatchValue(value=source_file)),
            ])
        ),
    )


def store_chunks(chunks, school_id: str, source_file: str):
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection_exists(client)
    delete_previous_version(client, school_id, source_file)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )
    ids = make_chunk_ids(chunks, school_id, source_file)
    vector_store.add_documents(chunks, ids=ids)
    print(f"{len(chunks)} chunks armazenados no Qdrant (colecao '{COLLECTION_NAME}')")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--school_id", required=True)
    parser.add_argument("--school_name", required=True)
    parser.add_argument("--document_type", required=True,
                         choices=["entrance_exam", "enrollment_docs", "deadlines",
                                  "general_info", "contact_info"])
    parser.add_argument("--academic_year", required=True)
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk_overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    source_file = os.path.basename(args.file)

    print(f"Carregando {args.file} ...")
    raw_docs = load_document(args.file)

    print(f"Dividindo em chunks (tamanho {args.chunk_size}, sobreposicao {args.chunk_overlap}) ...")
    chunks = chunk_document(raw_docs, args.chunk_size, args.chunk_overlap)

    print(f"Marcando {len(chunks)} chunks com metadados ...")
    chunks = attach_metadata(
        chunks, args.school_id, args.school_name, args.document_type,
        args.academic_year, source_file,
    )

    print("Gerando embeddings com EmbeddingGemma e salvando no Qdrant ...")
    store_chunks(chunks, args.school_id, source_file)


if __name__ == "__main__":
    main()
