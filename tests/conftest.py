"""
Configuração comum dos testes (pytest).

Cada teste roda com um banco, uma pasta de fotos e uma pasta de modelos
TEMPORÁRIOS, criados do zero e apagados no fim. Os dados reais do SIGA
(catraca.db, dados_biometricos/, ml/modelos/) nunca são tocados.

Rodar:  py -m pytest
"""
import os
import sys
import tempfile

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

# variáveis definidas ANTES de importar o app, para ele não criar nada na pasta do projeto
_PASTA_SESSAO = tempfile.mkdtemp(prefix="siga_testes_")
os.environ["SIGA_DADOS_DIR"] = _PASTA_SESSAO
os.environ["SIGA_ML_MODELOS_DIR"] = os.path.join(_PASTA_SESSAO, "modelos")
os.environ["SIGA_ML_RESULTADOS_DIR"] = os.path.join(_PASTA_SESSAO, "resultados")
os.environ.pop("SIGA_DEBUG", None)

import pytest  # noqa: E402

import app as siga  # noqa: E402
import reconhecimento_facial as facial  # noqa: E402


@pytest.fixture
def app(tmp_path):
    siga.app.config.update(
        TESTING=True,
        WTF_CSRF_ENABLED=False,
        SESSION_COOKIE_SECURE=False,
        DB_PATH=str(tmp_path / "catraca.db"),
        BIOMETRIA_DIR=str(tmp_path / "dados_biometricos"),
        ML_MODELOS_DIR=str(tmp_path / "modelos"),
        ML_RESULTADOS_DIR=str(tmp_path / "resultados"),
    )
    siga._falhas_login.clear()
    siga.ultimo_quadro_sala.clear()
    siga.ultimo_resultado_sala.clear()
    siga.desempenho_sala.clear()
    facial.invalidar_cache_usuario()
    siga.init_db()
    yield siga.app


@pytest.fixture
def cliente(app):
    return app.test_client()


@pytest.fixture
def logado(cliente):
    resposta = cliente.post("/login", data={"usuario": "admin", "senha": "catraca123"})
    assert resposta.status_code == 302
    return cliente


@pytest.fixture
def pasta_rostos(app):
    return facial.ROSTOS_DIR


def criar_usuario(cliente, nome="Pessoa Teste", codigo="100", consentimento=True, **extra):
    dados = {"nome": nome, "codigo": codigo, **extra}
    if consentimento:
        dados["consentimento"] = "sim"
    cliente.post("/cadastrar", data=dados)
    conn = siga.get_conn()
    linha = conn.execute("SELECT * FROM usuarios WHERE codigo = ?", (codigo,)).fetchone()
    conn.close()
    return linha
