"""Câmera da sala: cache do LBPH, rota de quadros, fluxo MJPEG e eventos.

As "fotos" aqui são texturas sorteadas, não rostos. Como o detector Haar não
acha rosto em textura, os testes que precisam de um "rosto" trocam a
detecção por uma função que devolve o centro da imagem.
"""
import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest

import app as siga
import reconhecimento_facial as facial
from conftest import RAIZ, criar_usuario


def _textura(semente, tamanho=(480, 640)):
    rng = np.random.default_rng(semente)
    return cv2.GaussianBlur(rng.integers(0, 256, (*tamanho, 3), dtype=np.uint8), (0, 0), 3)


def _jpeg(imagem):
    return cv2.imencode(".jpg", imagem)[1].tobytes()


def _detectar_centro(imagem):
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    h, w = cinza.shape
    x, y, lw, lh = w // 4, h // 4, w // 2, h // 2
    recorte = cinza[y:y + lh, x:x + lw]
    return cv2.resize(recorte, facial.TAMANHO_PADRAO), recorte, (x, y, lw, lh)


class _Upload:
    def __init__(self, conteudo, nome="foto.jpg"):
        self.filename, self._conteudo = nome, conteudo

    def read(self):
        return self._conteudo


@pytest.fixture
def deteccao_falsa(monkeypatch):
    monkeypatch.setattr(facial, "detectar_rosto", _detectar_centro)


# ---------------------------------------------------------------- cache LBPH

def test_caminho_rapido_da_a_mesma_distancia_que_o_lbph_original():
    for semente in range(6):
        a = cv2.cvtColor(_textura(semente, (200, 200)), cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(_textura(semente + 100, (200, 200)), cv2.COLOR_BGR2GRAY)
        rapido = facial.comparar_histogramas(facial.histograma_lbph(b), facial.histograma_lbph(a))
        assert rapido == facial.distancia_lbph(a, b)  # igualdade exata, não aproximada


def test_cache_so_recalcula_quando_as_fotos_mudam(app, deteccao_falsa, monkeypatch):
    for i in range(2):
        assert facial.salvar_foto_usuario(1, _Upload(_jpeg(_textura(i))))[0]
    chamadas = []
    original = facial.histograma_lbph
    monkeypatch.setattr(facial, "histograma_lbph", lambda r: chamadas.append(1) or original(r))
    rosto = _detectar_centro(_textura(50))[0]
    usuarios = [{"id": 1}]

    primeira = facial.distancias_por_usuario(rosto, usuarios)
    assert primeira[0][2] == 2 and len(chamadas) == 3     # 2 referências + o quadro
    chamadas.clear()
    assert facial.distancias_por_usuario(rosto, usuarios) == primeira
    assert len(chamadas) == 1                              # só o quadro novo

    # nova foto: o cache daquela pessoa é refeito
    facial.salvar_foto_usuario(1, _Upload(_jpeg(_textura(9))))
    chamadas.clear()
    terceira = facial.distancias_por_usuario(rosto, usuarios)
    assert terceira[0][2] == 3 and len(chamadas) == 4

    # foto apagada por fora do sistema: a assinatura da pasta muda e o cache é refeito
    os.remove(facial.fotos_usuario(1)[0])
    assert facial.distancias_por_usuario(rosto, usuarios)[0][2] == 2

    # exclusão das fotos: nada fica em memória
    facial.apagar_fotos_usuario(1)
    assert 1 not in facial._cache_usuarios
    assert facial.distancias_por_usuario(rosto, usuarios) == []


def test_resultado_com_cache_igual_ao_calculo_original(app, deteccao_falsa):
    for uid in (1, 2):
        for i in range(3):
            facial.salvar_foto_usuario(uid, _Upload(_jpeg(_textura(uid * 10 + i))))
    rosto = _detectar_centro(_textura(11))[0]
    obtido = dict((uid, d) for uid, d, _ in facial.distancias_por_usuario(rosto, [{"id": 1}, {"id": 2}]))
    for uid in (1, 2):
        refs = [facial.extrair_rosto(f) for f in facial.fotos_usuario(uid)]
        esperado = float(np.mean([facial.distancia_lbph(rosto, r) for r in refs]))
        assert obtido[uid] == esperado


# ------------------------------------------------------- rota que recebe quadros

def _sala(logado):
    logado.post("/salas/criar", data={"nome": "Laboratório"})
    return 1


def _arquivos(pasta):
    return sum(len(f) for _, _, f in os.walk(pasta))


def test_quadro_sem_rosto_em_jpeg_puro(logado, app):
    sala = _sala(logado)
    antes = _arquivos(app.config["BIOMETRIA_DIR"])
    r = logado.post(f"/salas/{sala}/analisar_frame", data=_jpeg(_textura(1)), content_type="image/jpeg")
    dados = r.get_json()
    assert dados["status"] == "sem_rosto" and dados["processamento_ms"] >= 0
    assert list(siga.ultimo_quadro_sala) == [sala]
    assert _arquivos(app.config["BIOMETRIA_DIR"]) == antes   # nada gravado em disco


def test_quadro_com_rosto_desenha_guarda_so_o_ultimo_e_respeita_cooldown(logado, app, deteccao_falsa):
    sala = _sala(logado)
    u = criar_usuario(logado, nome="João Teste", codigo="10")
    facial.salvar_foto_usuario(u["id"], _Upload(_jpeg(_textura(3))))
    quadro = _jpeg(_textura(3))

    r1 = logado.post(f"/salas/{sala}/analisar_frame", data=quadro, content_type="image/jpeg").get_json()
    r2 = logado.post(f"/salas/{sala}/analisar_frame", data=quadro, content_type="image/jpeg",
                     headers={"X-SIGA-Ida-Volta-Ms": "123"}).get_json()
    assert r1["status"] == "ok" and r1["nome"] == "João Teste" and r1["permitido"] is False
    assert r1["novo_evento"] is True and r2["novo_evento"] is False          # cooldown
    assert len(siga.ultimo_quadro_sala) == 1                                  # só o mais recente
    assert siga.ultimo_quadro_sala[sala][1] != quadro                         # caixa desenhada
    assert siga.ultimo_resultado_sala[sala]["seq"] == 2

    estado = logado.get(f"/salas/{sala}/status_ao_vivo").get_json()
    assert estado["tem_sinal"] and estado["resultado"]["nome"] == "João Teste"
    assert "usuario_id" not in estado["resultado"]
    assert estado["desempenho"]["amostras"] == 2
    assert estado["desempenho"]["ida_volta_ms_mediana"] == 123

    # revogar o consentimento tira da memória o quadro com o nome desenhado
    logado.post(f"/usuarios/{u['id']}/revogar_consentimento")
    assert sala not in siga.ultimo_quadro_sala and sala not in siga.ultimo_resultado_sala


def test_formato_antigo_base64_continua_aceito(logado):
    import base64
    sala = _sala(logado)
    texto = "data:image/jpeg;base64," + base64.b64encode(_jpeg(_textura(2))).decode()
    assert logado.post(f"/salas/{sala}/analisar_frame", json={"imagem": texto}).get_json()["status"] == "sem_rosto"
    assert logado.post(f"/salas/{sala}/analisar_frame", data=b"lixo", content_type="image/jpeg").status_code == 400


def test_quadro_expira_da_memoria(logado, monkeypatch):
    sala = _sala(logado)
    logado.post(f"/salas/{sala}/analisar_frame", data=_jpeg(_textura(1)), content_type="image/jpeg")
    instante, quadro = siga.ultimo_quadro_sala[sala]
    siga.ultimo_quadro_sala[sala] = (instante - siga.QUADRO_EXPIRA_SEGUNDOS - 1, quadro)
    assert logado.get(f"/salas/{sala}/status_ao_vivo").get_json()["tem_sinal"] is False
    assert sala not in siga.ultimo_quadro_sala


# ------------------------------------------------------------ fluxo e eventos

def test_fluxo_e_eventos_exigem_login(cliente):
    for url in ("/salas/1/fluxo", "/salas/1/eventos", "/salas/1/ultimo_quadro", "/salas/1/status_ao_vivo"):
        r = cliente.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_fluxo_mjpeg_entrega_quadros(logado):
    sala = _sala(logado)
    r = logado.get(f"/salas/{sala}/fluxo?duracao=0.3")
    assert r.status_code == 200
    assert r.mimetype == "multipart/x-mixed-replace"
    corpo = r.get_data()
    assert corpo.startswith(b"--quadro\r\nContent-Type: image/jpeg")
    assert b"\xff\xd8" in corpo                                  # início de um JPEG ("sem sinal")
    logado.post(f"/salas/{sala}/analisar_frame", data=_jpeg(_textura(1)), content_type="image/jpeg")
    corpo = logado.get(f"/salas/{sala}/fluxo?duracao=0.3").get_data()
    assert siga.ultimo_quadro_sala[sala][1] in corpo             # o quadro recebido aparece no fluxo


def test_eventos_sse(logado):
    sala = _sala(logado)
    logado.post(f"/salas/{sala}/analisar_frame", data=_jpeg(_textura(1)), content_type="image/jpeg")
    r = logado.get(f"/salas/{sala}/eventos?duracao=0.3")
    assert r.mimetype == "text/event-stream"
    texto = r.get_data(as_text=True)
    assert texto.startswith("retry:") and '"tem_sinal": true' in texto and '"sem_rosto"' in texto


def test_paginas_da_sala(logado):
    sala = _sala(logado)
    html = logado.get(f"/salas/{sala}/monitorar").get_data(as_text=True)
    assert "envio_adaptativo.js" in html and 'data-intervalo-min="400"' in html
    html = logado.get(f"/salas/{sala}/visualizar").get_data(as_text=True)
    assert f"/salas/{sala}/fluxo" in html and "EventSource" in html


# --------------------------------------------------------- laço de envio (JS)

@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js não instalado")
def test_laco_de_envio_nao_acumula_requisicoes():
    script = os.path.join(RAIZ, "tests", "js", "test_envio_adaptativo.js")
    r = subprocess.run(["node", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
