"""Consentimento, exclusão, revogação, validação de fotos e retenção."""
import io
import json
import os

import cv2
import numpy as np

import app as siga
import reconhecimento_facial as facial
from conftest import criar_usuario


def _jpeg_sem_rosto():
    imagem = np.full((240, 320, 3), 200, dtype=np.uint8)
    return cv2.imencode(".jpg", imagem)[1].tobytes()


def _colocar_foto_direto(pasta_rostos, usuario_id):
    """Cria um arquivo no lugar das fotos do usuário, só para testar se a
    exclusão apaga o que está no disco (não é um rosto)."""
    pasta = os.path.join(pasta_rostos, str(usuario_id))
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, "teste.jpg")
    with open(caminho, "wb") as f:
        f.write(_jpeg_sem_rosto())
    return pasta


def test_cadastro_sem_consentimento_e_recusado(logado):
    assert criar_usuario(logado, consentimento=False) is None


def test_cadastro_com_consentimento_guarda_data_e_versao(logado):
    u = criar_usuario(logado)
    assert u["consentimento_em"]
    assert u["politica_versao"] == siga.POLITICA_VERSAO


def test_exclusao_apaga_fotos_permissoes_e_anonimiza_historico(logado, pasta_rostos):
    u = criar_usuario(logado, nome="Fulano", codigo="555")
    pasta = _colocar_foto_direto(pasta_rostos, u["id"])
    logado.post("/salas/criar", data={"nome": "Lab"})
    logado.post("/salas/1/permissoes", data={"usuario_id": str(u["id"])})
    logado.post("/simular", data={"codigo": "555"})
    conn = siga.get_conn()
    conn.execute(
        "INSERT INTO avaliacoes (data_hora, usuario_real_id, pessoa_cadastrada, limiar_usado, aceito_pelo_limiar, "
        "alvo, acerto_limiar) VALUES ('2026-12-09', ?, 1, 58, 1, 1, 1)", (u["id"],))
    conn.commit()
    conn.close()

    logado.post(f"/usuarios/{u['id']}/excluir")

    assert not os.path.exists(pasta)
    conn = siga.get_conn()
    assert conn.execute("SELECT COUNT(*) FROM usuarios").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM sala_permissoes").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM avaliacoes").fetchone()[0] == 0
    registro = conn.execute("SELECT * FROM registros_acesso").fetchone()
    conn.close()
    assert registro is not None  # o histórico continua, para estatística
    assert registro["nome"] == siga.NOME_ANONIMIZADO
    assert registro["codigo"] is None and registro["usuario_id"] is None


def test_revogar_consentimento_apaga_biometria_e_mantem_codigo(logado, pasta_rostos):
    u = criar_usuario(logado, nome="Ciclana", codigo="777")
    outro = criar_usuario(logado, nome="Outra", codigo="778")
    pasta = _colocar_foto_direto(pasta_rostos, u["id"])
    conn = siga.get_conn()
    conn.execute(
        "INSERT INTO avaliacoes (data_hora, usuario_real_id, pessoa_cadastrada, candidato_id, distancias_json, "
        "limiar_usado, aceito_pelo_limiar, alvo, acerto_limiar) VALUES ('2026-12-09', ?, 1, ?, ?, 58, 1, 1, 1)",
        (u["id"], u["id"], json.dumps({str(u["id"]): 40.0})))
    conn.execute(
        "INSERT INTO avaliacoes (data_hora, usuario_real_id, pessoa_cadastrada, candidato_id, distancias_json, "
        "limiar_usado, aceito_pelo_limiar, alvo, acerto_limiar) VALUES ('2026-12-09', ?, 1, ?, ?, 58, 0, 0, 1)",
        (outro["id"], u["id"], json.dumps({str(u["id"]): 61.0, str(outro["id"]): 62.0})))
    conn.commit()
    conn.close()

    logado.post(f"/usuarios/{u['id']}/revogar_consentimento")

    assert not os.path.exists(pasta)
    conn = siga.get_conn()
    usuario = conn.execute("SELECT * FROM usuarios WHERE id = ?", (u["id"],)).fetchone()
    restantes = conn.execute("SELECT * FROM avaliacoes").fetchall()
    conn.close()
    assert usuario["consentimento_em"] is None and usuario["consentimento_revogado_em"]
    assert len(restantes) == 1  # a avaliação com o rosto dela foi apagada
    assert restantes[0]["candidato_id"] is None
    assert str(u["id"]) not in json.loads(restantes[0]["distancias_json"])
    # o acesso por código continua
    logado.post("/simular", data={"codigo": "777"})
    conn = siga.get_conn()
    assert conn.execute("SELECT liberado FROM registros_acesso ORDER BY id DESC").fetchone()[0] == 1
    conn.close()


def test_sem_consentimento_nao_aceita_fotos(logado, pasta_rostos):
    u = criar_usuario(logado, codigo="888")
    logado.post(f"/usuarios/{u['id']}/revogar_consentimento")
    logado.post(f"/usuarios/{u['id']}/adicionar_foto",
                data={"fotos": (io.BytesIO(_jpeg_sem_rosto()), "x.jpg")}, content_type="multipart/form-data")
    assert facial.fotos_usuario(u["id"]) == []


class _Upload:
    def __init__(self, nome, conteudo):
        self.filename = nome
        self._conteudo = conteudo

    def read(self):
        return self._conteudo


def test_foto_que_nao_e_imagem_e_recusada(app):
    ok, mensagem = facial.salvar_foto_usuario(1, _Upload("virus.exe", b"MZ..."))
    assert not ok and "não é uma imagem" in mensagem
    ok, mensagem = facial.salvar_foto_usuario(1, _Upload("falsa.jpg", b"isto nao e jpeg"))
    assert not ok and "não pôde ser lido" in mensagem


def test_foto_sem_rosto_e_recusada(app):
    ok, mensagem = facial.salvar_foto_usuario(1, _Upload("parede.jpg", _jpeg_sem_rosto()))
    assert not ok and "Nenhum rosto" in mensagem
    assert facial.fotos_usuario(1) == []


def test_catraca_facial_nao_grava_a_foto(logado, app):
    pasta = app.config["BIOMETRIA_DIR"]
    antes = sum(len(arquivos) for _, _, arquivos in os.walk(pasta))
    logado.post("/simular_facial", data={"foto": (io.BytesIO(_jpeg_sem_rosto()), "captura.jpg")},
                content_type="multipart/form-data")
    depois = sum(len(arquivos) for _, _, arquivos in os.walk(pasta))
    assert antes == depois
    assert not os.path.exists(os.path.join(siga.BASE_DIR, "static", "capturas"))


def test_miniatura_exige_login(cliente):
    assert cliente.get("/usuarios/1/miniatura").status_code == 302


def test_avaliacao_sem_rosto_nao_grava_nada(logado, pasta_rostos):
    criar_usuario(logado)
    # sem foto cadastrada ninguém é avaliável; a rota recusa sem gravar
    logado.post("/avaliacao", data={"pessoa_real": "nao_cadastrada", "iluminacao": "boa", "angulo": "frontal",
                                    "foto": (io.BytesIO(_jpeg_sem_rosto()), "a.jpg")},
                content_type="multipart/form-data")
    conn = siga.get_conn()
    assert conn.execute("SELECT COUNT(*) FROM avaliacoes").fetchone()[0] == 0
    conn.close()


def test_banco_novo_nao_tem_dados_de_exemplo(app):
    conn = siga.get_conn()
    for tabela in ("usuarios", "salas", "registros_acesso", "eventos_sala", "avaliacoes"):
        assert conn.execute(f"SELECT COUNT(*) FROM {tabela}").fetchone()[0] == 0, tabela
    assert conn.execute("SELECT COUNT(*) FROM admins").fetchone()[0] == 1
    conn.close()
