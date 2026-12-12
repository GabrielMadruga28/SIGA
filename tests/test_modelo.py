"""Rota de previsão, página do modelo e treino.

ATENÇÃO: as linhas de `avaliacoes` criadas em `_inserir_tentativas_de_teste`
são geradas por sorteio SÓ para verificar se o código de treino funciona de
ponta a ponta. Ficam num banco temporário apagado no fim do teste, nunca no
catraca.db, e os números que saem delas NÃO são resultado do SIGA e não
podem ir para nenhum documento.
"""
import json
import os

import numpy as np

import app as siga
from ml import modelo_verificacao as mv


def _inserir_tentativas_de_teste(por_classe=15):
    rng = np.random.default_rng(0)
    conn = siga.get_conn()
    for alvo in (1, 0):
        for _ in range(por_classe):
            menor = rng.normal(48 if alvo else 61, 4)
            segunda = menor + rng.uniform(0.5, 8)
            conn.execute(
                "INSERT INTO avaliacoes (data_hora, usuario_real_id, pessoa_cadastrada, candidato_id, menor_distancia, "
                "segunda_distancia, margem, qtd_fotos_candidato, n_comparados, largura_rosto, proporcao_rosto, nitidez, "
                "brilho, contraste, iluminacao, angulo, limiar_usado, aceito_pelo_limiar, alvo, acerto_limiar) "
                "VALUES ('2026-12-09 10:00:00', NULL, ?, 1, ?, ?, ?, 3, 2, ?, ?, ?, ?, ?, 'boa', 'frontal', 58, ?, ?, ?)",
                (alvo, menor, segunda, segunda - menor, rng.uniform(120, 300), rng.uniform(0.2, 0.5),
                 rng.uniform(50, 400), rng.uniform(80, 170), rng.uniform(30, 60),
                 int(menor <= 58), alvo, int((menor <= 58) == bool(alvo))))
    conn.commit()
    conn.close()


def test_api_prever_exige_login(cliente):
    assert cliente.post("/api/prever", json={"caracteristicas": {"menor_distancia": 40}}).status_code == 401
    assert cliente.get("/api/modelo").status_code == 401


def test_api_prever_sem_modelo_usa_limiar(logado):
    r = logado.post("/api/prever", json={"caracteristicas": {"menor_distancia": 40}}).get_json()
    assert r["fonte"] == "limiar" and r["decisao"] == "liberar"
    assert "Ainda não há modelo" in r["mensagem"]
    r = logado.post("/api/prever", json={"caracteristicas": {"menor_distancia": 62}}).get_json()
    assert r["decisao"] == "bloquear"


def test_api_prever_valida_entrada(logado):
    assert logado.post("/api/prever", json={}).status_code == 400
    assert logado.post("/api/prever", json={"caracteristicas": {"menor_distancia": "abc"}}).status_code == 400
    assert logado.post("/api/prever", json={"imagem": "nao-e-base64!!"}).status_code == 400


def test_pagina_do_modelo_sem_dados(logado):
    html = logado.get("/modelo").get_data(as_text=True)
    assert "ainda sem dados reais coletados" in html.lower()
    r = logado.post("/modelo/treinar", follow_redirects=True).get_data(as_text=True)
    assert "Dados insuficientes" in r
    assert logado.get("/api/modelo").get_json()["modelo_disponivel"] is False


def test_nao_ativa_modelo_que_nao_existe(logado):
    logado.post("/modelo/usar", data={"usar": "1"})
    assert siga.ler_config("usar_modelo", "0") != "1"


def test_treino_salva_modelo_sem_nomes_e_api_passa_a_usar(logado, app):
    logado.post("/cadastrar", data={"nome": "Nome Que Nao Pode Vazar", "codigo": "321", "consentimento": "sim"})
    _inserir_tentativas_de_teste()
    logado.post("/modelo/treinar")

    assert os.path.isfile(os.path.join(app.config["ML_MODELOS_DIR"], mv.ARQUIVO_MODELO))
    caminho_metricas = os.path.join(app.config["ML_RESULTADOS_DIR"], "metricas.json")
    texto = open(caminho_metricas, encoding="utf-8").read()
    assert "Nome Que Nao Pode Vazar" not in texto
    metricas = json.loads(texto)
    # o modelo é sempre comparado com a linha de base e com o limiar fixo de 58
    for nome in (mv.NOME_BASELINE, mv.NOME_LIMIAR, "Regressão Logística", "Árvore de Decisão", "Random Forest"):
        assert nome in metricas["modelos"]
    teste = metricas["limiar_probabilidade"]["teste"]
    assert {"taxa_falsa_aceitacao", "taxa_falsa_rejeicao", "matriz_confusao"} <= teste.keys()
    assert metricas["aviso_confiabilidade"]  # 15 por classe: tem que avisar que não é conclusivo
    assert "usuario_real_id" not in texto and "distancias_json" not in texto

    r = logado.post("/api/prever", json={"caracteristicas": {"menor_distancia": 45, "segunda_distancia": 52,
                                                            "margem": 7}}).get_json()
    assert r["fonte"] == "modelo"
    assert r["decisao"] in ("liberar", "bloquear")
    assert "aviso" in r  # 15 por classe ainda é menos que o mínimo para ser conclusivo

    assert logado.get("/modelo").status_code == 200
    assert logado.get("/modelo/figura/matriz_confusao.png").status_code == 200
    assert logado.get("/modelo/figura/..%2Fsegredo.png").status_code == 404

    # só depois do botão explícito a catraca passa a usar o modelo
    assert siga.usar_modelo_ativado() is False
    logado.post("/modelo/usar", data={"usar": "1"})
    assert siga.usar_modelo_ativado() is True
    logado.post("/modelo/usar", data={"usar": "0"})
    assert siga.usar_modelo_ativado() is False
