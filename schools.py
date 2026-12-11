"""
schools.py — nomes oficiais das escolas, usado pelo webhook na mensagem de
boas-vindas.

O assistente atende uma escola so (SCHOOL_ID no webhook), entao nao ha
mais "qual escola?" nem correspondencia aproximada de nomes. Se o projeto
voltar a atender varias escolas, e aqui que o registro cresce (e, mais
adiante, vira uma tabela de banco de dados).
"""

# school_id -> nome oficial
SCHOOLS = {
    "042": "Escola Estadual Joao Pessoa",
}


def school_name(school_id: str) -> str:
    return SCHOOLS.get(school_id, school_id)
