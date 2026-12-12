"""Login obrigatório, redirecionamento aberto, CSRF, bloqueio de login e senha."""
import re

import app as siga

PUBLICAS = {"login", "logout", "privacidade", "licenca", "saude", "static"}


def _rotas_protegidas(app):
    for regra in app.url_map.iter_rules():
        if regra.endpoint in PUBLICAS:
            continue
        url = re.sub(r"<(?:int:)?[^>]+>", "1", regra.rule)
        for metodo in sorted(regra.methods - {"HEAD", "OPTIONS"}):
            yield regra.endpoint, metodo, url


def test_todas_as_rotas_de_gestao_exigem_login(app, cliente):
    verificadas = 0
    for endpoint, metodo, url in _rotas_protegidas(app):
        resposta = cliente.open(url, method=metodo)
        if url.startswith("/api/"):
            assert resposta.status_code == 401, f"{metodo} {url} deveria exigir login"
        else:
            assert resposta.status_code == 302, f"{metodo} {url} deveria exigir login"
            assert "/login" in resposta.headers["Location"]
        verificadas += 1
    assert verificadas > 30  # garante que o teste realmente percorreu as rotas


def test_paginas_publicas_abrem_sem_login(cliente):
    for url in ("/login", "/privacidade", "/licenca", "/saude"):
        assert cliente.get(url).status_code == 200


def test_login_nao_redireciona_para_site_externo(cliente):
    for destino in ("https://site-falso.com", "//site-falso.com", "/\\site-falso.com", "javascript:alert(1)"):
        resposta = cliente.post(f"/login?proximo={destino}", data={"usuario": "admin", "senha": "catraca123"})
        assert resposta.status_code == 302
        assert resposta.headers["Location"] == "/"
        cliente.get("/logout")


def test_login_volta_para_caminho_interno(cliente):
    resposta = cliente.post("/login?proximo=/salas", data={"usuario": "admin", "senha": "catraca123"})
    assert resposta.headers["Location"] == "/salas"


def test_senha_errada_nao_entra(cliente):
    resposta = cliente.post("/login", data={"usuario": "admin", "senha": "errada"})
    assert resposta.status_code == 200
    assert "incorretos" in resposta.get_data(as_text=True)
    assert cliente.get("/").status_code == 302


def test_bloqueio_apos_muitas_tentativas(cliente):
    for _ in range(siga.MAX_TENTATIVAS_LOGIN):
        cliente.post("/login", data={"usuario": "admin", "senha": "errada"})
    resposta = cliente.post("/login", data={"usuario": "admin", "senha": "catraca123"})
    assert resposta.status_code == 429


def test_csrf_bloqueia_formulario_sem_token(app, cliente):
    app.config["WTF_CSRF_ENABLED"] = True
    try:
        resposta = cliente.post("/login", data={"usuario": "admin", "senha": "catraca123"})
        assert resposta.status_code == 302
        assert cliente.get("/").status_code == 302  # continua deslogado
        assert cliente.post("/api/prever", json={}).status_code == 401  # sem login: pede login
    finally:
        app.config["WTF_CSRF_ENABLED"] = False


def test_csrf_bloqueia_api_logado_sem_token(app, logado):
    app.config["WTF_CSRF_ENABLED"] = True
    try:
        resposta = logado.post("/api/prever", json={"caracteristicas": {"menor_distancia": 40}})
        assert resposta.status_code == 400
        assert "CSRF" in resposta.get_json()["mensagem"]
    finally:
        app.config["WTF_CSRF_ENABLED"] = False


def test_depurador_desligado_por_padrao():
    assert siga._env_bool("SIGA_DEBUG", False) is False
    assert siga.app.debug is False


def test_secret_key_nao_e_valor_fixo_conhecido():
    assert siga.app.config["SECRET_KEY"] != "chave-de-desenvolvimento-troque-em-producao"
    assert len(siga.app.config["SECRET_KEY"]) >= 32


def test_cabecalhos_de_seguranca(cliente):
    resposta = cliente.get("/login")
    assert resposta.headers["X-Content-Type-Options"] == "nosniff"
    assert resposta.headers["X-Frame-Options"] == "DENY"


def test_troca_de_senha(logado):
    r = logado.post("/conta/senha", data={"senha_atual": "errada", "senha_nova": "novasenha1",
                                         "senha_confirmacao": "novasenha1"}, follow_redirects=True)
    assert "incorreta" in r.get_data(as_text=True)
    r = logado.post("/conta/senha", data={"senha_atual": "catraca123", "senha_nova": "curta",
                                         "senha_confirmacao": "curta"}, follow_redirects=True)
    assert "pelo menos" in r.get_data(as_text=True)
    logado.post("/conta/senha", data={"senha_atual": "catraca123", "senha_nova": "novasenha1",
                                     "senha_confirmacao": "novasenha1"})
    logado.get("/logout")
    assert logado.post("/login", data={"usuario": "admin", "senha": "catraca123"}).status_code == 200
    assert logado.post("/login", data={"usuario": "admin", "senha": "novasenha1"}).status_code == 302


def test_senha_padrao_continua_catraca123():
    assert siga.ADMIN_PADRAO_SENHA == "catraca123"
