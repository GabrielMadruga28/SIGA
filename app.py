from flask import (
    Flask, render_template, request, redirect, url_for, jsonify,
    session, Response, send_file, flash, abort
)
from flask_wtf.csrf import CSRFProtect, CSRFError
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.middleware.proxy_fix import ProxyFix
from urllib.parse import urlparse
import sqlite3
from datetime import datetime, time as dtime
import os
import io
import csv
import time
import json
import base64
import shutil
import secrets
import functools
import re
import numpy as np
import cv2
import reconhecimento_facial as facial

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------- CONFIGURAÇÃO (por variável de ambiente) ----------
# Nada de segredo fica escrito no código. Veja o arquivo .env.example para a
# lista de variáveis. Sem nenhuma variável definida, o sistema roda em modo
# local, com o depurador DESLIGADO.

def _env_bool(nome, padrao=False):
    valor = os.environ.get(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


def _carregar_secret_key(pasta_dados):
    """A SECRET_KEY assina o cookie de sessão (o "crachá" do admin logado).
    Se alguém descobrir essa chave, consegue forjar um login. Por isso:
    1) em produção ela vem da variável de ambiente SECRET_KEY;
    2) rodando local sem a variável, o sistema gera uma chave aleatória na
       primeira execução e guarda no arquivo .secret_key (que não vai pro Git).
    """
    chave = os.environ.get("SECRET_KEY")
    if chave:
        return chave
    caminho = os.path.join(pasta_dados, ".secret_key")
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            chave = f.read().strip()
        if chave:
            return chave
    chave = secrets.token_hex(32)
    os.makedirs(pasta_dados, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(chave)
    return chave


DADOS_DIR = os.environ.get("SIGA_DADOS_DIR") or BASE_DIR

app = Flask(__name__)
app.config.update(
    SECRET_KEY=_carregar_secret_key(DADOS_DIR),
    DB_PATH=os.path.join(DADOS_DIR, "catraca.db"),
    BIOMETRIA_DIR=os.path.join(DADOS_DIR, "dados_biometricos"),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,      # uploads de no máximo 16 MB
    SESSION_COOKIE_HTTPONLY=True,             # JavaScript não lê o cookie
    SESSION_COOKIE_SAMESITE="Lax",            # cookie não vai em POST de outro site
    # só via HTTPS (local com certificado adhoc ou no deploy)
    SESSION_COOKIE_SECURE=_env_bool("SIGA_COOKIE_SEGURO", _env_bool("SIGA_HTTPS_LOCAL", True)),
    WTF_CSRF_TIME_LIMIT=None,                 # token vale enquanto a sessão durar
    # SIGA_HOSPEDADO=1 no deploy: mostra o aviso de que o disco da hospedagem
    # gratuita é temporário (dados e fotos podem sumir a cada reinício)
    HOSPEDADO=_env_bool("SIGA_HOSPEDADO", False),
    ML_MODELOS_DIR=os.environ.get("SIGA_ML_MODELOS_DIR") or os.path.join(BASE_DIR, "ml", "modelos"),
    ML_RESULTADOS_DIR=os.environ.get("SIGA_ML_RESULTADOS_DIR") or os.path.join(BASE_DIR, "ml", "resultados"),
)

# Versão da Política de Privacidade. Fica gravada junto com o consentimento de
# cada pessoa: se a política mudar, dá para saber qual versão ela aceitou.
POLITICA_VERSAO = "2.0 (dezembro de 2026)"

# Atrás do proxy da plataforma de deploy (Render, por exemplo), o HTTPS chega
# ao proxy e ele repassa para o app. O ProxyFix faz o Flask enxergar o
# endereço e o protocolo originais. Só ligue quando houver proxy de verdade.
if _env_bool("SIGA_ATRAS_DE_PROXY", False):
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

# Proteção CSRF: todo formulário POST precisa mandar um token secreto que só
# as páginas do próprio SIGA conhecem. Isso impede que um site malicioso,
# aberto no navegador do admin logado, envie um formulário escondido para,
# por exemplo, excluir usuários.
csrf = CSRFProtect(app)

# Guarda em memória SÓ o quadro mais recente de cada sala (JPEG já com a caixa
# do rosto desenhada) e o último resultado do reconhecimento, para a tela de
# visualização ao vivo. Cada quadro novo substitui o anterior. Nada disso vai
# para o banco nem para o disco, e expira depois de QUADRO_EXPIRA_SEGUNDOS.
#
# IMPORTANTE para o deploy: esses dicionários ficam na memória do PROCESSO.
# Por isso o gunicorn roda com 1 worker (1 processo) e várias threads: todas
# as requisições (o celular enviando e o computador assistindo) enxergam a
# mesma memória. Com 2 workers, o computador poderia cair no processo que
# nunca recebeu o quadro.
ultimo_quadro_sala = {}       # sala_id -> (instante, bytes JPEG)
ultimo_resultado_sala = {}    # sala_id -> dict com nome/permitido/quando/seq
desempenho_sala = {}          # sala_id -> deque com os tempos (só números) das últimas análises
QUADRO_EXPIRA_SEGUNDOS = 10   # quadro mais velho que isso é apagado da memória
SEM_SINAL_SEGUNDOS = 4        # sem quadro novo há esse tempo: a tela mostra "sem sinal"
FLUXO_MAX_SEGUNDOS = 600      # cada conexão de fluxo é renovada pelo navegador a cada 10 min
INTERVALO_MIN_ENVIO_MS = int(os.environ.get("SIGA_INTERVALO_MIN_MS", "400"))

# Credenciais padrão do administrador, criadas na primeira execução SE ainda
# não existir nenhum admin no banco. A senha pode ser trocada pela tela
# "Trocar senha". No deploy, a variável SIGA_ADMIN_SENHA define a senha
# inicial (o padrão continua catraca123 para rodar local).
ADMIN_PADRAO_USUARIO = "admin"
ADMIN_PADRAO_SENHA = "catraca123"

# autores do projeto (aparecem nas páginas "Licença e Autores" e "Privacidade
# e LGPD"). Preencha o e-mail de cada um pra ele aparecer no cartão; se ficar
# vazio, a linha de contato simplesmente não é exibida.
AUTORES = [
    {"nome": "Gabriel Henrique Madruga Neres", "email": "Gabriel97mneres@gmail.com"},
    {"nome": "João Pedro Batista de Oliveira Santos", "email": ""},
]
INSTITUICAO = "Universidade Evangélica de Goiás (UniEVANGÉLICA)"
ANO_PROJETO = 2026

# Proteção simples contra tentativa de adivinhar a senha: depois de
# MAX_TENTATIVAS_LOGIN erros do mesmo IP em JANELA_LOGIN_SEGUNDOS, o login
# fica bloqueado para esse IP até a janela passar.
MAX_TENTATIVAS_LOGIN = 5
JANELA_LOGIN_SEGUNDOS = 10 * 60
_falhas_login = {}  # ip -> [instantes das falhas]


def pasta_rostos():
    return os.path.join(app.config["BIOMETRIA_DIR"], "rostos")


def get_conn():
    conn = sqlite3.connect(app.config["DB_PATH"])
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(os.path.dirname(app.config["DB_PATH"]) or ".", exist_ok=True)
    facial.configurar_pasta(pasta_rostos())

    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS usuarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT NOT NULL,
            codigo TEXT NOT NULL UNIQUE,
            ativo INTEGER NOT NULL DEFAULT 1,
            hora_inicio TEXT,
            hora_fim TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS registros_acesso (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            codigo TEXT,
            usuario_id INTEGER,
            nome TEXT,
            data_hora TEXT NOT NULL,
            liberado INTEGER NOT NULL,
            metodo TEXT NOT NULL DEFAULT 'codigo',
            confianca REAL,
            FOREIGN KEY (usuario_id) REFERENCES usuarios (id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            usuario TEXT NOT NULL UNIQUE,
            senha_hash TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS salas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT NOT NULL UNIQUE
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sala_permissoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sala_id INTEGER NOT NULL,
            usuario_id INTEGER NOT NULL,
            FOREIGN KEY (sala_id) REFERENCES salas (id),
            FOREIGN KEY (usuario_id) REFERENCES usuarios (id),
            UNIQUE (sala_id, usuario_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS eventos_sala (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sala_id INTEGER NOT NULL,
            usuario_id INTEGER,
            nome TEXT NOT NULL,
            data_hora TEXT NOT NULL,
            permitido INTEGER NOT NULL,
            confianca REAL,
            visto INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (sala_id) REFERENCES salas (id),
            FOREIGN KEY (usuario_id) REFERENCES usuarios (id)
        )
    """)
    conn.commit()

    # migração simples: bancos de versões anteriores sem essas colunas
    colunas_registros = [c["name"] for c in conn.execute("PRAGMA table_info(registros_acesso)")]
    if "metodo" not in colunas_registros:
        conn.execute("ALTER TABLE registros_acesso ADD COLUMN metodo TEXT NOT NULL DEFAULT 'codigo'")
    if "confianca" not in colunas_registros:
        conn.execute("ALTER TABLE registros_acesso ADD COLUMN confianca REAL")

    colunas_usuarios = [c["name"] for c in conn.execute("PRAGMA table_info(usuarios)")]
    for coluna in ("hora_inicio", "hora_fim", "consentimento_em", "politica_versao", "consentimento_revogado_em"):
        if coluna not in colunas_usuarios:
            conn.execute(f"ALTER TABLE usuarios ADD COLUMN {coluna} TEXT")

    # Tentativas da tela "Avaliação do reconhecimento". Cada linha guarda SÓ os
    # números extraídos da foto (a imagem é descartada) e a verdade informada
    # pelo administrador. É a base de treino do modelo supervisionado.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS avaliacoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT NOT NULL,
            usuario_real_id INTEGER,          -- quem realmente estava na foto (NULL = não cadastrada)
            pessoa_cadastrada INTEGER NOT NULL,
            candidato_id INTEGER,             -- usuário mais parecido segundo o LBPH
            menor_distancia REAL,
            segunda_distancia REAL,
            margem REAL,
            qtd_fotos_candidato INTEGER,
            n_comparados INTEGER,
            largura_rosto REAL,
            proporcao_rosto REAL,
            nitidez REAL,
            brilho REAL,
            contraste REAL,
            distancias_json TEXT,             -- distância média até cada usuário {id: distância}
            iluminacao TEXT,
            angulo TEXT,
            limiar_usado REAL NOT NULL,
            aceito_pelo_limiar INTEGER NOT NULL,
            alvo INTEGER NOT NULL,            -- 1 = candidato é a pessoa certa, 0 = não é
            acerto_limiar INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS configuracoes (
            chave TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        )
    """)
    conn.commit()

    # cria o admin padrão se ainda não existir nenhum
    existe_admin = conn.execute("SELECT COUNT(*) AS n FROM admins").fetchone()["n"]
    if existe_admin == 0:
        senha_inicial = os.environ.get("SIGA_ADMIN_SENHA") or ADMIN_PADRAO_SENHA
        conn.execute(
            "INSERT INTO admins (usuario, senha_hash) VALUES (?, ?)",
            (ADMIN_PADRAO_USUARIO, generate_password_hash(senha_inicial)),
        )
        conn.commit()
    conn.close()


def migrar_pastas_antigas():
    """Até o Ciclo 2 as fotos ficavam em static/rostos e static/capturas,
    que o Flask serve SEM login. Se essas pastas existirem, as fotos são
    movidas para fora de static. Nada é apagado automaticamente: as capturas
    antigas vão para dados_biometricos/capturas_antigas e o sistema avisa no
    terminal que elas podem ser excluídas."""
    rostos_antigos = os.path.join(BASE_DIR, "static", "rostos")
    if os.path.isdir(rostos_antigos):
        for nome in os.listdir(rostos_antigos):
            origem = os.path.join(rostos_antigos, nome)
            destino = os.path.join(pasta_rostos(), nome)
            if os.path.isdir(origem) and not os.path.exists(destino):
                shutil.move(origem, destino)
        if not os.listdir(rostos_antigos):
            os.rmdir(rostos_antigos)
        else:
            print("[SIGA] Aviso: static/rostos ainda tem arquivos que não foram movidos. Confira manualmente.")

    capturas_antigas = os.path.join(BASE_DIR, "static", "capturas")
    if os.path.isdir(capturas_antigas):
        destino = os.path.join(app.config["BIOMETRIA_DIR"], "capturas_antigas")
        if os.listdir(capturas_antigas):
            os.makedirs(destino, exist_ok=True)
            for nome in os.listdir(capturas_antigas):
                shutil.move(os.path.join(capturas_antigas, nome), os.path.join(destino, nome))
            print(
                "[SIGA] As fotos antigas da catraca simulada foram movidas para "
                f"{destino}. Elas não são mais necessárias e podem ser apagadas."
            )
        os.rmdir(capturas_antigas)


def inicializar():
    init_db()
    migrar_pastas_antigas()


# ---------- CONFIGURAÇÕES, CONSENTIMENTO E DECISÃO DE ACESSO ----------

def ler_config(chave, padrao=None):
    conn = get_conn()
    linha = conn.execute("SELECT valor FROM configuracoes WHERE chave = ?", (chave,)).fetchone()
    conn.close()
    return linha["valor"] if linha else padrao


def gravar_config(chave, valor):
    conn = get_conn()
    conn.execute(
        "INSERT INTO configuracoes (chave, valor) VALUES (?, ?) "
        "ON CONFLICT(chave) DO UPDATE SET valor = excluded.valor",
        (chave, str(valor)),
    )
    conn.commit()
    conn.close()


def usar_modelo_ativado():
    """Por padrão a decisão de acesso usa o limiar fixo de 58. O modelo
    treinado só entra na decisão real depois que o administrador ativa a
    opção "usar modelo treinado" na página Modelo."""
    return ler_config("usar_modelo", "0") == "1"


def usuarios_reconheciveis(conn, so_ativos=True):
    """Só entram na comparação facial os usuários com consentimento ativo.
    Quem revogou o consentimento (ou nunca deu) não tem o rosto comparado."""
    filtro = "AND ativo = 1" if so_ativos else ""
    return conn.execute(
        f"SELECT * FROM usuarios WHERE consentimento_em IS NOT NULL {filtro}"
    ).fetchall()


def carregar_modelo_verificacao():
    from ml import modelo_verificacao as mv
    return mv.carregar_modelo(app.config["ML_MODELOS_DIR"])


def decidir_acesso(imagem, usuarios):
    """Analisa a imagem e decide se o usuário mais parecido deve ser aceito.
    Devolve as características da tentativa mais:
      usuario_id (aceito ou None), metodo_decisao ('limiar' ou 'modelo'),
      probabilidade (só quando o modelo decide)."""
    car = facial.analisar_imagem(imagem, usuarios)
    car["metodo_decisao"] = "limiar"
    car["probabilidade"] = None
    if not car["rosto_detectado"]:
        car["usuario_id"] = None
        return car
    aceito = car["aceito_pelo_limiar"]
    if usar_modelo_ativado() and car.get("candidato_id") is not None:
        pacote = carregar_modelo_verificacao()
        if pacote is not None:
            from ml import modelo_verificacao as mv
            previsao = mv.prever(pacote, car)
            aceito = previsao["decisao"] == "liberar"
            car["metodo_decisao"] = "modelo"
            car["probabilidade"] = previsao["probabilidade_pessoa_certa"]
    car["usuario_id"] = car["candidato_id"] if aceito else None
    return car


# ---------- SEGURANÇA GERAL ----------

@app.after_request
def cabecalhos_seguranca(resposta):
    """Cabeçalhos HTTP que dizem ao navegador para ser mais cuidadoso."""
    resposta.headers.setdefault("X-Content-Type-Options", "nosniff")
    resposta.headers.setdefault("X-Frame-Options", "DENY")
    resposta.headers.setdefault("Referrer-Policy", "same-origin")
    resposta.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    return resposta


@app.errorhandler(CSRFError)
def erro_csrf(erro):
    if request.path.startswith("/api/") or request.is_json:
        if not session.get("admin_logado"):
            # sem login, a resposta certa é "faça login", não "falta o token"
            return jsonify({"status": "erro", "mensagem": "Login necessário."}), 401
        return jsonify({"status": "erro", "mensagem": "Token de segurança (CSRF) ausente ou inválido."}), 400
    flash("A página expirou ou o formulário veio de fora do SIGA. Tente de novo.", "erro")
    origem = urlparse(request.referrer or "")
    voltar = origem.path if origem.netloc == request.host and _destino_seguro(origem.path) else None
    return redirect(voltar or url_for("login"))


@app.errorhandler(413)
def arquivo_grande(_erro):
    flash("Arquivo grande demais. O limite é de 16 MB por envio.", "erro")
    return redirect(url_for("index"))


@app.context_processor
def variaveis_globais():
    return {"hospedado": app.config["HOSPEDADO"], "tem_pagina_modelo": "modelo" in app.view_functions,
            "politica_versao": POLITICA_VERSAO}


# ---------- AUTENTICAÇÃO ----------

def login_obrigatorio(rota):
    """Decorator: protege uma rota, exigindo que o admin esteja logado.
    Páginas mandam pra tela de login; rotas /api/ devolvem erro 401 em JSON."""
    @functools.wraps(rota)
    def rota_protegida(*args, **kwargs):
        if not session.get("admin_logado"):
            if request.path.startswith("/api/"):
                return jsonify({"status": "erro", "mensagem": "Login necessário."}), 401
            return redirect(url_for("login", proximo=request.path))
        return rota(*args, **kwargs)
    return rota_protegida


def _destino_seguro(destino):
    """Evita o "redirecionamento aberto": depois do login, só aceitamos
    voltar para um caminho DENTRO do SIGA (que começa com uma barra só).
    Endereços como https://site-falso.com ou //site-falso.com são recusados,
    senão alguém poderia mandar um link do SIGA que, depois do login, leva a
    vítima para uma página falsa."""
    if not destino or not isinstance(destino, str):
        return False
    if not destino.startswith("/") or destino.startswith("//") or "\\" in destino:
        return False
    partes = urlparse(destino)
    return not partes.scheme and not partes.netloc


def _ip_cliente():
    return request.remote_addr or "desconhecido"


def _login_bloqueado(ip):
    agora = time.time()
    falhas = [t for t in _falhas_login.get(ip, []) if agora - t < JANELA_LOGIN_SEGUNDOS]
    _falhas_login[ip] = falhas
    return len(falhas) >= MAX_TENTATIVAS_LOGIN


@app.route("/login", methods=["GET", "POST"])
def login():
    erro = None
    if request.method == "POST":
        ip = _ip_cliente()
        if _login_bloqueado(ip):
            erro = "Muitas tentativas erradas. Aguarde alguns minutos e tente de novo."
            return render_template("login.html", erro=erro), 429

        usuario = request.form.get("usuario", "").strip()
        senha = request.form.get("senha", "")

        conn = get_conn()
        admin = conn.execute("SELECT * FROM admins WHERE usuario = ?", (usuario,)).fetchone()
        conn.close()

        if admin and check_password_hash(admin["senha_hash"], senha):
            _falhas_login.pop(ip, None)
            session.clear()
            session["admin_logado"] = True
            session["admin_usuario"] = admin["usuario"]
            proximo = request.args.get("proximo")
            if not _destino_seguro(proximo):
                proximo = url_for("index")
            return redirect(proximo)

        _falhas_login.setdefault(ip, []).append(time.time())
        erro = "Usuário ou senha incorretos."

    return render_template("login.html", erro=erro)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


TAMANHO_MINIMO_SENHA = 8


@app.route("/conta/senha", methods=["GET", "POST"])
@login_obrigatorio
def trocar_senha():
    if request.method == "POST":
        atual = request.form.get("senha_atual", "")
        nova = request.form.get("senha_nova", "")
        confirmacao = request.form.get("senha_confirmacao", "")

        conn = get_conn()
        admin = conn.execute(
            "SELECT * FROM admins WHERE usuario = ?", (session.get("admin_usuario"),)
        ).fetchone()

        if admin is None or not check_password_hash(admin["senha_hash"], atual):
            flash("A senha atual está incorreta.", "erro")
        elif len(nova) < TAMANHO_MINIMO_SENHA:
            flash(f"A nova senha precisa ter pelo menos {TAMANHO_MINIMO_SENHA} caracteres.", "erro")
        elif nova != confirmacao:
            flash("A confirmação não é igual à nova senha.", "erro")
        elif nova == atual:
            flash("A nova senha precisa ser diferente da atual.", "erro")
        else:
            conn.execute(
                "UPDATE admins SET senha_hash = ? WHERE id = ?",
                (generate_password_hash(nova), admin["id"]),
            )
            conn.commit()
            conn.close()
            flash("Senha alterada com sucesso.", "sucesso")
            return redirect(url_for("index"))
        conn.close()

    return render_template("trocar_senha.html", tamanho_minimo=TAMANHO_MINIMO_SENHA)


# ---------- HORÁRIOS PERMITIDOS ----------

def _parse_hora(texto):
    """Converte 'HH:MM' em um objeto time. Devolve None se vazio/inválido."""
    if not texto:
        return None
    try:
        h, m = texto.split(":")[:2]
        return dtime(int(h), int(m))
    except (ValueError, AttributeError):
        return None


def dentro_do_horario_permitido(usuario, agora=None):
    """Verifica se o horário atual está dentro da janela permitida do
    usuário. Se ele não tiver horário configurado (hora_inicio/hora_fim
    vazios), o acesso é permitido a qualquer hora. O parâmetro `agora`
    existe para os testes poderem simular qualquer horário."""
    inicio = _parse_hora(usuario["hora_inicio"])
    fim = _parse_hora(usuario["hora_fim"])

    if inicio is None or fim is None:
        return True  # sem restrição de horário cadastrada

    if agora is None:
        agora = datetime.now().time()

    if inicio <= fim:
        # janela normal, ex.: 08:00 às 18:00
        return inicio <= agora <= fim
    # janela que cruza a meia-noite, ex.: 22:00 às 06:00
    return agora >= inicio or agora <= fim


# ---------- PÁGINAS ----------

@app.route("/")
@login_obrigatorio
def index():
    conn = get_conn()
    registros = conn.execute(
        "SELECT * FROM registros_acesso ORDER BY id DESC LIMIT 50"
    ).fetchall()
    conn.close()
    mensagem = request.args.get("mensagem")
    resultado = request.args.get("resultado")
    if resultado not in {"liberado", "bloqueado"}:
        resultado = None
    return render_template(
        "index.html", registros=registros, mensagem=mensagem, resultado=resultado,
        limiar=facial.LIMIAR_CONFIANCA,
    )


@app.route("/usuarios")
@login_obrigatorio
def usuarios():
    conn = get_conn()
    lista = conn.execute("SELECT * FROM usuarios ORDER BY nome").fetchall()
    conn.close()

    usuarios_com_foto = []
    for u in lista:
        u_dict = dict(u)
        qtd_fotos = len(facial.fotos_usuario(u["id"]))
        u_dict["tem_foto"] = qtd_fotos > 0
        u_dict["qtd_fotos"] = qtd_fotos
        usuarios_com_foto.append(u_dict)

    return render_template("usuarios.html", usuarios=usuarios_com_foto)


@app.route("/usuarios/<int:usuario_id>/miniatura")
@login_obrigatorio
def miniatura_usuario(usuario_id):
    """Entrega a primeira foto do usuário SÓ para quem está logado. Antes a
    foto ficava em static/ e qualquer pessoa com o endereço conseguia abrir."""
    caminho = facial.caminho_foto_usuario(usuario_id)
    if caminho is None:
        abort(404)
    resposta = send_file(caminho, mimetype="image/jpeg")
    resposta.headers["Cache-Control"] = "private, no-store"
    return resposta


# ---------- AÇÕES ----------

def _salvar_fotos(usuario_id, fotos):
    """Salva as fotos enviadas e avisa o admin sobre as que foram recusadas."""
    salvas = 0
    for foto in fotos:
        ok, resultado = facial.salvar_foto_usuario(usuario_id, foto)
        if ok:
            salvas += 1
        else:
            flash(resultado, "erro")
    if salvas:
        flash(f"{salvas} foto{'s' if salvas != 1 else ''} salva{'s' if salvas != 1 else ''}.", "sucesso")
    return salvas


@app.route("/cadastrar", methods=["POST"])
@login_obrigatorio
def cadastrar():
    nome = request.form.get("nome", "").strip()
    codigo = request.form.get("codigo", "").strip()
    hora_inicio = request.form.get("hora_inicio", "").strip() or None
    hora_fim = request.form.get("hora_fim", "").strip() or None
    fotos = [f for f in request.files.getlist("fotos") if f and f.filename]

    if not nome or not codigo:
        flash("Preencha o nome e o código.", "erro")
        return redirect(url_for("usuarios"))

    # Consentimento obrigatório (LGPD, art. 11, I): sem a caixa marcada, nada
    # é cadastrado. Guardamos quando foi dado e qual versão da política valia.
    if request.form.get("consentimento") != "sim":
        flash("O cadastro só pode ser feito se a pessoa leu a Política de Privacidade e consentiu "
              "com o uso do rosto. Marque a caixa de consentimento.", "erro")
        return redirect(url_for("usuarios"))

    conn = get_conn()
    try:
        cursor = conn.execute(
            "INSERT INTO usuarios (nome, codigo, ativo, hora_inicio, hora_fim, consentimento_em, politica_versao) "
            "VALUES (?, ?, 1, ?, ?, ?, ?)",
            (nome, codigo, hora_inicio, hora_fim, datetime.now().strftime("%d/%m/%Y %H:%M:%S"), POLITICA_VERSAO),
        )
        usuario_id = cursor.lastrowid
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        flash(f"Já existe um usuário com o código {codigo}.", "erro")
        return redirect(url_for("usuarios"))
    conn.close()

    flash(f"{nome} foi cadastrado.", "sucesso")
    salvas = _salvar_fotos(usuario_id, fotos)
    if salvas == 1:
        flash("Com uma foto só, o reconhecimento pode confundir pessoas. Envie de 2 a 5 fotos.", "aviso")
    return redirect(url_for("usuarios"))


@app.route("/usuarios/<int:usuario_id>/horario", methods=["POST"])
@login_obrigatorio
def atualizar_horario(usuario_id):
    """Atualiza (ou remove) a janela de horário permitido de um usuário."""
    hora_inicio = request.form.get("hora_inicio", "").strip() or None
    hora_fim = request.form.get("hora_fim", "").strip() or None

    conn = get_conn()
    conn.execute(
        "UPDATE usuarios SET hora_inicio = ?, hora_fim = ? WHERE id = ?",
        (hora_inicio, hora_fim, usuario_id),
    )
    conn.commit()
    conn.close()
    flash("Horário atualizado.", "sucesso")
    return redirect(url_for("usuarios"))


@app.route("/usuarios/<int:usuario_id>/adicionar_foto", methods=["POST"])
@login_obrigatorio
def adicionar_foto(usuario_id):
    conn = get_conn()
    usuario = conn.execute("SELECT * FROM usuarios WHERE id = ?", (usuario_id,)).fetchone()
    conn.close()
    if usuario is None:
        abort(404)
    if not usuario["consentimento_em"]:
        flash(f"{usuario['nome']} não tem consentimento ativo. Registre o consentimento antes de enviar fotos.", "erro")
        return redirect(url_for("usuarios"))
    fotos = [f for f in request.files.getlist("fotos") if f and f.filename]
    _salvar_fotos(usuario_id, fotos)
    return redirect(url_for("usuarios"))


def _apagar_biometria_usuario(conn, usuario_id):
    """Remove tudo o que é biométrico ou derivado do rosto de uma pessoa:
    as avaliações em que ela era a pessoa da foto, a ligação com ela nas
    avaliações de outras pessoas e a distância até ela guardada no JSON.
    As fotos do disco são apagadas por quem chama esta função."""
    conn.execute("DELETE FROM avaliacoes WHERE usuario_real_id = ?", (usuario_id,))
    conn.execute("UPDATE avaliacoes SET candidato_id = NULL WHERE candidato_id = ?", (usuario_id,))
    for linha in conn.execute("SELECT id, distancias_json FROM avaliacoes WHERE distancias_json IS NOT NULL").fetchall():
        try:
            distancias = json.loads(linha["distancias_json"])
        except ValueError:
            continue
        if str(usuario_id) in distancias:
            distancias.pop(str(usuario_id))
            conn.execute("UPDATE avaliacoes SET distancias_json = ? WHERE id = ?",
                         (json.dumps(distancias), linha["id"]))


@app.route("/usuarios/<int:usuario_id>/consentimento", methods=["POST"])
@login_obrigatorio
def registrar_consentimento(usuario_id):
    """Registra (ou registra de novo, depois de uma revogação) o consentimento."""
    if request.form.get("consentimento") != "sim":
        flash("Marque a caixa confirmando que a pessoa leu a política e consentiu.", "erro")
        return redirect(url_for("usuarios"))
    conn = get_conn()
    conn.execute(
        "UPDATE usuarios SET consentimento_em = ?, politica_versao = ?, consentimento_revogado_em = NULL WHERE id = ?",
        (datetime.now().strftime("%d/%m/%Y %H:%M:%S"), POLITICA_VERSAO, usuario_id),
    )
    conn.commit()
    conn.close()
    flash("Consentimento registrado. Agora é possível enviar as fotos.", "sucesso")
    return redirect(url_for("usuarios"))


@app.route("/usuarios/<int:usuario_id>/revogar_consentimento", methods=["POST"])
@login_obrigatorio
def revogar_consentimento(usuario_id):
    """Revogação do consentimento (LGPD, art. 18, IX): apaga as fotos e os
    dados biométricos da pessoa. O cadastro continua (nome, código, horário),
    então ela ainda pode entrar pelo código, mas o rosto deixa de ser usado."""
    conn = get_conn()
    usuario = conn.execute("SELECT * FROM usuarios WHERE id = ?", (usuario_id,)).fetchone()
    if usuario is None:
        conn.close()
        abort(404)
    _apagar_biometria_usuario(conn, usuario_id)
    conn.execute(
        "UPDATE usuarios SET consentimento_em = NULL, consentimento_revogado_em = ? WHERE id = ?",
        (datetime.now().strftime("%d/%m/%Y %H:%M:%S"), usuario_id),
    )
    conn.commit()
    conn.close()
    _esquecer_pessoa_ao_vivo(usuario_id)
    fotos = facial.apagar_fotos_usuario(usuario_id)
    flash(f"Consentimento de {usuario['nome']} revogado: {fotos} foto(s) e os dados biométricos foram apagados. "
          "O acesso por código continua disponível.", "sucesso")
    return redirect(url_for("usuarios"))


@app.route("/usuarios/<int:usuario_id>/toggle", methods=["POST"])
@login_obrigatorio
def toggle_usuario(usuario_id):
    conn = get_conn()
    conn.execute("UPDATE usuarios SET ativo = 1 - ativo WHERE id = ?", (usuario_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("usuarios"))


NOME_ANONIMIZADO = "Usuário excluído"


def excluir_dados_usuario(usuario_id):
    """Eliminação dos dados do titular (LGPD, art. 18, VI):
    - apaga as fotos do rosto do disco;
    - apaga as permissões de sala e o cadastro;
    - mantém as linhas do histórico (para as estatísticas continuarem
      corretas), mas ANONIMIZADAS: sem nome, sem código e sem ligação com o
      cadastro. É o que a página /privacidade promete.
    Devolve quantas fotos foram apagadas."""
    conn = get_conn()
    usuario = conn.execute("SELECT * FROM usuarios WHERE id = ?", (usuario_id,)).fetchone()
    if usuario is None:
        conn.close()
        return None

    conn.execute(
        "UPDATE registros_acesso SET nome = ?, codigo = NULL, usuario_id = NULL WHERE usuario_id = ?",
        (NOME_ANONIMIZADO, usuario_id),
    )
    conn.execute(
        "UPDATE eventos_sala SET nome = ?, usuario_id = NULL WHERE usuario_id = ?",
        (NOME_ANONIMIZADO, usuario_id),
    )
    _apagar_biometria_usuario(conn, usuario_id)
    conn.execute("DELETE FROM sala_permissoes WHERE usuario_id = ?", (usuario_id,))
    conn.execute("DELETE FROM usuarios WHERE id = ?", (usuario_id,))
    conn.commit()
    conn.close()

    _esquecer_pessoa_ao_vivo(usuario_id)
    return facial.apagar_fotos_usuario(usuario_id)


def _esquecer_pessoa_ao_vivo(usuario_id):
    """A tela ao vivo guarda em memória o último quadro (com o nome desenhado)
    e o último resultado. Se eles forem dessa pessoa, são descartados."""
    for sala_id, resultado in list(ultimo_resultado_sala.items()):
        if resultado.get("usuario_id") == usuario_id:
            ultimo_resultado_sala.pop(sala_id, None)
            ultimo_quadro_sala.pop(sala_id, None)


@app.route("/usuarios/<int:usuario_id>/excluir", methods=["POST"])
@login_obrigatorio
def excluir_usuario(usuario_id):
    fotos_apagadas = excluir_dados_usuario(usuario_id)
    if fotos_apagadas is None:
        flash("Usuário não encontrado.", "erro")
    else:
        flash(
            f"Usuário excluído. {fotos_apagadas} foto{'s' if fotos_apagadas != 1 else ''} "
            "apagada(s) e histórico anonimizado.",
            "sucesso",
        )
    return redirect(url_for("usuarios"))


# ---------- SALAS E MONITORAMENTO AO VIVO ----------

COOLDOWN_ALERTA_SEGUNDOS = 20  # evita logar o mesmo evento a cada quadro


@app.route("/salas")
@login_obrigatorio
def salas():
    conn = get_conn()
    lista = conn.execute("SELECT * FROM salas ORDER BY nome").fetchall()

    salas_info = []
    for s in lista:
        qtd_permitidos = conn.execute(
            "SELECT COUNT(*) AS n FROM sala_permissoes WHERE sala_id = ?", (s["id"],)
        ).fetchone()["n"]
        qtd_alertas = conn.execute(
            "SELECT COUNT(*) AS n FROM eventos_sala WHERE sala_id = ? AND permitido = 0 AND visto = 0",
            (s["id"],),
        ).fetchone()["n"]
        s_dict = dict(s)
        s_dict["qtd_permitidos"] = qtd_permitidos
        s_dict["qtd_alertas"] = qtd_alertas
        salas_info.append(s_dict)

    conn.close()
    return render_template("salas.html", salas=salas_info)


@app.route("/salas/criar", methods=["POST"])
@login_obrigatorio
def criar_sala():
    nome = request.form.get("nome", "").strip()
    if nome:
        conn = get_conn()
        try:
            conn.execute("INSERT INTO salas (nome) VALUES (?)", (nome,))
            conn.commit()
            flash(f"Sala {nome} cadastrada.", "sucesso")
        except sqlite3.IntegrityError:
            flash(f"Já existe uma sala chamada {nome}.", "erro")
        conn.close()
    return redirect(url_for("salas"))


@app.route("/salas/<int:sala_id>/excluir", methods=["POST"])
@login_obrigatorio
def excluir_sala(sala_id):
    conn = get_conn()
    conn.execute("DELETE FROM sala_permissoes WHERE sala_id = ?", (sala_id,))
    conn.execute("DELETE FROM eventos_sala WHERE sala_id = ?", (sala_id,))
    conn.execute("DELETE FROM salas WHERE id = ?", (sala_id,))
    conn.commit()
    conn.close()
    ultimo_quadro_sala.pop(sala_id, None)
    ultimo_resultado_sala.pop(sala_id, None)
    desempenho_sala.pop(sala_id, None)
    return redirect(url_for("salas"))


@app.route("/salas/<int:sala_id>/permissoes", methods=["GET", "POST"])
@login_obrigatorio
def sala_permissoes(sala_id):
    conn = get_conn()
    sala = conn.execute("SELECT * FROM salas WHERE id = ?", (sala_id,)).fetchone()
    if sala is None:
        conn.close()
        return redirect(url_for("salas"))

    if request.method == "POST":
        ids_permitidos = set()
        for valor in request.form.getlist("usuario_id"):
            if valor.isdigit():
                ids_permitidos.add(int(valor))
        conn.execute("DELETE FROM sala_permissoes WHERE sala_id = ?", (sala_id,))
        for usuario_id in ids_permitidos:
            conn.execute(
                "INSERT INTO sala_permissoes (sala_id, usuario_id) "
                "SELECT ?, id FROM usuarios WHERE id = ?",
                (sala_id, usuario_id),
            )
        conn.commit()
        conn.close()
        flash("Permissões salvas.", "sucesso")
        return redirect(url_for("salas"))

    todos_usuarios = conn.execute("SELECT * FROM usuarios ORDER BY nome").fetchall()
    permitidos_ids = {
        row["usuario_id"]
        for row in conn.execute(
            "SELECT usuario_id FROM sala_permissoes WHERE sala_id = ?", (sala_id,)
        ).fetchall()
    }
    conn.close()

    usuarios_marcados = [
        {**dict(u), "permitido": u["id"] in permitidos_ids} for u in todos_usuarios
    ]
    return render_template("sala_permissoes.html", sala=sala, usuarios=usuarios_marcados)


@app.route("/salas/<int:sala_id>/monitorar")
@login_obrigatorio
def sala_monitorar(sala_id):
    conn = get_conn()
    sala = conn.execute("SELECT * FROM salas WHERE id = ?", (sala_id,)).fetchone()
    conn.close()
    if sala is None:
        return redirect(url_for("salas"))
    return render_template("sala_monitorar.html", sala=sala, intervalo_min_ms=INTERVALO_MIN_ENVIO_MS)


def _identidade_evento_recente(conn, sala_id, usuario_id, nome):
    """Verifica se já existe um evento igual (mesma sala + mesma pessoa
    ou mesmo 'desconhecido') registrado há menos de COOLDOWN_ALERTA_SEGUNDOS.
    Evita lotar o histórico/alertas com um evento por quadro da câmera."""
    if usuario_id is not None:
        ultimo = conn.execute(
            """SELECT data_hora FROM eventos_sala
               WHERE sala_id = ? AND usuario_id = ?
               ORDER BY id DESC LIMIT 1""",
            (sala_id, usuario_id),
        ).fetchone()
    else:
        ultimo = conn.execute(
            """SELECT data_hora FROM eventos_sala
               WHERE sala_id = ? AND usuario_id IS NULL AND nome = ?
               ORDER BY id DESC LIMIT 1""",
            (sala_id, nome),
        ).fetchone()

    if ultimo is None:
        return False

    instante = datetime.strptime(ultimo["data_hora"], "%d/%m/%Y %H:%M:%S")
    return (datetime.now() - instante).total_seconds() < COOLDOWN_ALERTA_SEGUNDOS


@app.route("/salas/<int:sala_id>/analisar_frame", methods=["POST"])
@login_obrigatorio
def sala_analisar_frame(sala_id):
    """Recebe um quadro da câmera (celular), reconhece o rosto, verifica se
    a pessoa tem permissão pra estar nessa sala e registra um evento
    (liberado ou alerta). O quadro é analisado em memória e não é salvo.

    O celular manda o quadro reduzido (no máximo 640 px de largura) como
    JPEG puro no corpo da requisição (Content-Type: image/jpeg). Por
    compatibilidade, ainda aceita o formato antigo: JSON {"imagem": base64}."""
    chegada = time.time()
    inicio = time.perf_counter()
    if request.mimetype and request.mimetype.startswith("image/"):
        binario = request.get_data(cache=False)
    else:
        dados = request.get_json(silent=True) or {}
        imagem_base64 = dados.get("imagem", "")
        if "," in imagem_base64:
            imagem_base64 = imagem_base64.split(",", 1)[1]
        try:
            binario = base64.b64decode(imagem_base64)
        except (ValueError, TypeError):
            binario = b""
    imagem = facial.decodificar_imagem(binario)
    if imagem is None:
        return jsonify({"status": "erro", "mensagem": "Não foi possível ler a imagem enviada."}), 400

    conn = get_conn()
    sala = conn.execute("SELECT * FROM salas WHERE id = ?", (sala_id,)).fetchone()
    if sala is None:
        conn.close()
        return jsonify({"status": "erro", "mensagem": "Sala não encontrada."}), 404

    resultado = decidir_acesso(imagem, usuarios_reconheciveis(conn))

    if not resultado["rosto_detectado"]:
        conn.close()
        _publicar_ao_vivo(sala_id, imagem, binario, None, None, None, None, chegada, inicio)
        return jsonify({"status": "sem_rosto", "mensagem": "Nenhum rosto no quadro.",
                        "processamento_ms": _ms_desde(inicio)})
    resultado["confianca"] = resultado.get("menor_distancia")

    if resultado["usuario_id"] is None:
        usuario_id = None
        nome = "Pessoa não identificada"
        permitido = False
    else:
        usuario = conn.execute(
            "SELECT * FROM usuarios WHERE id = ?", (resultado["usuario_id"],)
        ).fetchone()
        usuario_id = usuario["id"]
        nome = usuario["nome"]
        tem_permissao = conn.execute(
            "SELECT 1 FROM sala_permissoes WHERE sala_id = ? AND usuario_id = ?",
            (sala_id, usuario_id),
        ).fetchone()
        permitido = tem_permissao is not None

    duplicado = _identidade_evento_recente(conn, sala_id, usuario_id, nome)

    if not duplicado:
        conn.execute(
            """INSERT INTO eventos_sala (sala_id, usuario_id, nome, data_hora, permitido, confianca)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                sala_id, usuario_id, nome,
                datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                int(permitido), resultado["confianca"],
            ),
        )
        conn.commit()

    conn.close()

    _publicar_ao_vivo(sala_id, imagem, binario, resultado.get("caixa"), nome, permitido, usuario_id,
                      chegada, inicio)

    return jsonify({
        "status": "ok",
        "nome": nome,
        "permitido": permitido,
        "novo_evento": not duplicado,
        "processamento_ms": _ms_desde(inicio),
    })


def _ms_desde(inicio):
    return round((time.perf_counter() - inicio) * 1000, 1)


# Cores da paleta do SIGA, em BGR (a ordem de cores do OpenCV)
_COR_LIBERADO = (61, 128, 21)    # #15803D (--cor-sucesso-solido)
_COR_ALERTA = (38, 38, 220)      # #DC2626 (--cor-erro)


def _texto_ascii(texto):
    """As fontes do OpenCV não têm acento: 'João' vira 'Joao' no desenho."""
    import unicodedata
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def _desenhar_resultado(imagem, caixa, nome, permitido):
    """Desenha, sobre o quadro, a caixa em volta do rosto e uma etiqueta com o
    nome: verde se a pessoa pode estar na sala, vermelho se é alerta."""
    x, y, w, h = caixa
    cor = _COR_LIBERADO if permitido else _COR_ALERTA
    espessura = max(2, imagem.shape[1] // 240)
    cv2.rectangle(imagem, (x, y), (x + w, y + h), cor, espessura)
    rotulo = _texto_ascii(f"{nome} - {'LIBERADO' if permitido else 'ALERTA'}")
    escala = max(0.5, imagem.shape[1] / 1100)
    (tw, th), base = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    topo = y - th - base - 8 if y - th - base - 8 >= 0 else y + h
    cv2.rectangle(imagem, (x, topo), (x + tw + 12, topo + th + base + 8), cor, -1)
    cv2.putText(imagem, rotulo, (x + 6, topo + th + 4), cv2.FONT_HERSHEY_SIMPLEX, escala,
                (255, 255, 255), 1, cv2.LINE_AA)
    return imagem


def _publicar_ao_vivo(sala_id, imagem, binario, caixa, nome, permitido, usuario_id, chegada, inicio):
    """Atualiza o que a tela de visualização mostra: o quadro mais recente
    (com a caixa desenhada, quando há rosto) e o último resultado. O anterior
    é simplesmente substituído; nada fica guardado além disso."""
    if caixa is not None:
        ok, buffer = cv2.imencode(".jpg", _desenhar_resultado(imagem, caixa, nome, permitido),
                                  [cv2.IMWRITE_JPEG_QUALITY, 75])
        quadro = buffer.tobytes() if ok else binario
    else:
        quadro = binario
    processamento = _ms_desde(inicio)
    anterior = ultimo_resultado_sala.get(sala_id) or {}
    ultimo_quadro_sala[sala_id] = (chegada, quadro)
    ultimo_resultado_sala[sala_id] = {
        "seq": anterior.get("seq", 0) + 1,
        "status": "ok" if caixa is not None else "sem_rosto",
        "nome": nome, "permitido": permitido, "usuario_id": usuario_id,
        "quando": datetime.fromtimestamp(chegada).strftime("%H:%M:%S"),
        "processamento_ms": processamento,
    }
    # só números: quando chegou, quanto o servidor levou e quanto o celular
    # mediu de ida e volta no quadro anterior (cabeçalho enviado por ele)
    try:
        ida_volta = float(request.headers.get("X-SIGA-Ida-Volta-Ms", ""))
    except ValueError:
        ida_volta = None
    from collections import deque
    desempenho_sala.setdefault(sala_id, deque(maxlen=120)).append(
        {"chegada": chegada, "processamento_ms": processamento, "ida_volta_ms": ida_volta})


def resumo_desempenho(sala_id, janela_segundos=10):
    """Quadros analisados por segundo e tempos medianos nos últimos segundos."""
    import statistics
    agora = time.time()
    itens = [d for d in list(desempenho_sala.get(sala_id, ())) if agora - d["chegada"] <= janela_segundos]
    if len(itens) < 2:
        return {"quadros_por_segundo": None, "processamento_ms_mediana": None,
                "ida_volta_ms_mediana": None, "amostras": len(itens)}
    duracao = itens[-1]["chegada"] - itens[0]["chegada"]
    ida_volta = [d["ida_volta_ms"] for d in itens if d["ida_volta_ms"] is not None]
    return {
        "quadros_por_segundo": round((len(itens) - 1) / duracao, 2) if duracao > 0 else None,
        "processamento_ms_mediana": round(statistics.median(d["processamento_ms"] for d in itens), 1),
        "ida_volta_ms_mediana": round(statistics.median(ida_volta), 1) if ida_volta else None,
        "amostras": len(itens),
    }


def _quadro_recente(sala_id, idade_max=None):
    """Devolve (instante, quadro) se o último quadro da sala for recente.
    Quadros com mais de QUADRO_EXPIRA_SEGUNDOS são apagados da memória."""
    item = ultimo_quadro_sala.get(sala_id)
    if item is None:
        return None
    idade = time.time() - item[0]
    if idade > QUADRO_EXPIRA_SEGUNDOS:
        ultimo_quadro_sala.pop(sala_id, None)
        return None
    if idade_max is not None and idade > idade_max:
        return None
    return item


@app.route("/salas/<int:sala_id>/visualizar")
@login_obrigatorio
def sala_visualizar(sala_id):
    """Tela pra abrir NO COMPUTADOR: mostra o que a câmera do celular está
    vendo junto com o último resultado do reconhecimento."""
    conn = get_conn()
    sala = conn.execute("SELECT * FROM salas WHERE id = ?", (sala_id,)).fetchone()
    conn.close()
    if sala is None:
        return redirect(url_for("salas"))
    return render_template("sala_visualizar.html", sala=sala)


_imagem_sem_sinal_cache = []


def _imagem_sem_sinal():
    """Imagem escura com 'Aguardando sinal da camera...' (feita uma vez só)."""
    if not _imagem_sem_sinal_cache:
        imagem_vazia = np.full((360, 640, 3), (42, 23, 15), dtype=np.uint8)
        cv2.putText(imagem_vazia, "Aguardando sinal da camera...", (30, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 232, 226), 2, cv2.LINE_AA)
        _imagem_sem_sinal_cache.append(cv2.imencode(".jpg", imagem_vazia)[1].tobytes())
    return _imagem_sem_sinal_cache[0]


SEM_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"}


@app.route("/salas/<int:sala_id>/ultimo_quadro")
@login_obrigatorio
def sala_ultimo_quadro(sala_id):
    """Uma foto só (JPEG) com o último quadro da sala. Fica como alternativa;
    a tela de visualização usa o fluxo contínuo abaixo."""
    item = _quadro_recente(sala_id)
    return Response(item[1] if item else _imagem_sem_sinal(), mimetype="image/jpeg", headers=SEM_CACHE)


def _gerar_fluxo_mjpeg(sala_id, duracao_max):
    """Fluxo MJPEG: uma resposta HTTP que nunca termina e manda um JPEG atrás
    do outro (multipart/x-mixed-replace). O navegador mostra cada parte no
    lugar da anterior, como um vídeo. Só lê o quadro mais recente da memória;
    não guarda nada. Sem quadro novo, repete a imagem a cada segundo, o que
    também serve para perceber quando o navegador fechou a conexão."""
    inicio = time.time()
    enviado = None
    ultimo_envio = 0.0
    while time.time() - inicio < duracao_max:
        item = _quadro_recente(sala_id, idade_max=SEM_SINAL_SEGUNDOS)
        agora = time.time()
        if item is not None and item[0] != enviado:
            enviado, quadro = item
        elif agora - ultimo_envio >= 1.0:
            quadro = item[1] if item is not None else _imagem_sem_sinal()
        else:
            time.sleep(0.02)
            continue
        ultimo_envio = agora
        yield (b"--quadro\r\nContent-Type: image/jpeg\r\nContent-Length: "
               + str(len(quadro)).encode() + b"\r\n\r\n" + quadro + b"\r\n")


@app.route("/salas/<int:sala_id>/fluxo")
@login_obrigatorio
def sala_fluxo(sala_id):
    duracao = min(float(request.args.get("duracao", FLUXO_MAX_SEGUNDOS)), FLUXO_MAX_SEGUNDOS)
    return Response(_gerar_fluxo_mjpeg(sala_id, duracao),
                    mimetype="multipart/x-mixed-replace; boundary=quadro", headers=SEM_CACHE)


def _estado_ao_vivo(sala_id):
    tem_sinal = _quadro_recente(sala_id, idade_max=SEM_SINAL_SEGUNDOS) is not None
    resultado = ultimo_resultado_sala.get(sala_id) if tem_sinal else None
    if resultado is not None:
        resultado = {k: v for k, v in resultado.items() if k != "usuario_id"}
    return {"resultado": resultado, "tem_sinal": tem_sinal, "desempenho": resumo_desempenho(sala_id)}


def _gerar_eventos(sala_id, duracao_max):
    """Server-Sent Events: manda o resultado assim que ele muda (e um
    'batimento' a cada 2 s com o estado do sinal)."""
    inicio = time.time()
    ultimo_seq, ultimo_envio, ultimo_sinal = None, 0.0, None
    yield "retry: 1500\n\n"
    while time.time() - inicio < duracao_max:
        estado = _estado_ao_vivo(sala_id)
        seq = (estado["resultado"] or {}).get("seq")
        agora = time.time()
        if seq != ultimo_seq or estado["tem_sinal"] != ultimo_sinal or agora - ultimo_envio >= 2.0:
            ultimo_seq, ultimo_sinal, ultimo_envio = seq, estado["tem_sinal"], agora
            yield "data: " + json.dumps(estado, ensure_ascii=False) + "\n\n"
        time.sleep(0.05)


@app.route("/salas/<int:sala_id>/eventos")
@login_obrigatorio
def sala_eventos(sala_id):
    duracao = min(float(request.args.get("duracao", FLUXO_MAX_SEGUNDOS)), FLUXO_MAX_SEGUNDOS)
    return Response(_gerar_eventos(sala_id, duracao), mimetype="text/event-stream", headers=SEM_CACHE)


@app.route("/salas/<int:sala_id>/status_ao_vivo")
@login_obrigatorio
def sala_status_ao_vivo(sala_id):
    """O mesmo estado do fluxo de eventos, numa resposta JSON comum. Usado
    pelo script ml/medir_latencia.py."""
    return jsonify(_estado_ao_vivo(sala_id))


# ---------- ALERTAS ----------

@app.route("/alertas")
@login_obrigatorio
def alertas():
    mostrar_todos = request.args.get("todos") == "1"
    filtro_visto = "" if mostrar_todos else "AND eventos_sala.visto = 0"
    conn = get_conn()
    eventos = conn.execute(
        f"""SELECT eventos_sala.*, salas.nome AS sala_nome
            FROM eventos_sala JOIN salas ON salas.id = eventos_sala.sala_id
            WHERE eventos_sala.permitido = 0 {filtro_visto}
            ORDER BY eventos_sala.id DESC LIMIT 200"""
    ).fetchall()
    conn.close()
    return render_template("alertas.html", eventos=eventos, mostrar_todos=mostrar_todos)


@app.route("/alertas/<int:evento_id>/marcar_visto", methods=["POST"])
@login_obrigatorio
def marcar_alerta_visto(evento_id):
    conn = get_conn()
    conn.execute("UPDATE eventos_sala SET visto = 1 WHERE id = ?", (evento_id,))
    conn.commit()
    conn.close()
    return redirect(url_for("alertas"))


@app.route("/api/alertas/contagem")
@login_obrigatorio
def api_alertas_contagem():
    conn = get_conn()
    contagem = conn.execute(
        "SELECT COUNT(*) AS n FROM eventos_sala WHERE permitido = 0 AND visto = 0"
    ).fetchone()["n"]
    conn.close()
    return jsonify({"contagem": contagem})


# ---------- CATRACA SIMULADA ----------

def _registrar_acesso(codigo, usuario_id, nome, liberado, metodo, confianca=None):
    conn = get_conn()
    conn.execute(
        """INSERT INTO registros_acesso
           (codigo, usuario_id, nome, data_hora, liberado, metodo, confianca)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (codigo, usuario_id, nome, datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
         int(liberado), metodo, confianca),
    )
    conn.commit()
    conn.close()


@app.route("/simular", methods=["POST"])
@login_obrigatorio
def simular():
    """Simula a leitura de um cartão/código na catraca."""
    codigo = request.form.get("codigo", "").strip()
    conn = get_conn()
    usuario = conn.execute("SELECT * FROM usuarios WHERE codigo = ?", (codigo,)).fetchone()
    conn.close()

    mensagem = None
    liberado = bool(usuario and usuario["ativo"] == 1)
    nome = usuario["nome"] if usuario else "Desconhecido"
    usuario_id = usuario["id"] if usuario else None

    if usuario is None:
        mensagem = "Código não cadastrado."
    elif not liberado:
        mensagem = f"{nome} está com o cadastro inativo."
    elif not dentro_do_horario_permitido(usuario):
        liberado = False
        mensagem = f"{nome} está fora do horário permitido ({usuario['hora_inicio']}–{usuario['hora_fim']})."
    else:
        mensagem = f"Bem-vindo(a), {nome}."

    _registrar_acesso(codigo, usuario_id, nome, liberado, "codigo")
    return redirect(url_for("index", mensagem=mensagem, resultado="liberado" if liberado else "bloqueado"))


@app.route("/simular_facial", methods=["POST"])
@login_obrigatorio
def simular_facial():
    """Simula a catraca por reconhecimento facial: recebe uma foto, compara
    com as fotos dos usuários cadastrados e libera se reconhecer alguém ativo
    e dentro do horário.

    Retenção: a foto é lida e analisada SÓ na memória e descartada logo
    depois do reconhecimento. Nada é gravado em disco (antes ela ficava para
    sempre em static/capturas). No histórico fica apenas o resultado."""
    foto = request.files.get("foto")

    if not foto or not foto.filename:
        return redirect(url_for("index"))

    imagem = facial.decodificar_imagem(foto.read())
    if imagem is None:
        return redirect(url_for(
            "index", mensagem="O arquivo enviado não é uma imagem válida.", resultado="bloqueado"
        ))

    conn = get_conn()
    resultado_facial = decidir_acesso(imagem, usuarios_reconheciveis(conn, so_ativos=False))
    resultado_facial["confianca"] = resultado_facial.get("menor_distancia")
    del imagem  # descarta a foto assim que o reconhecimento termina

    codigo_registro = "NÃO CADASTRADO"

    if not resultado_facial["rosto_detectado"]:
        nome = "Nenhum rosto detectado"
        usuario_id = None
        liberado = False
        mensagem = "Não conseguimos identificar um rosto nessa foto. Tente outra, bem de frente e com boa iluminação."
    elif resultado_facial["usuario_id"] is None:
        nome = "Rosto não reconhecido"
        usuario_id = None
        liberado = False
        mensagem = "Rosto detectado, mas não bate com nenhum usuário cadastrado."
    else:
        usuario = conn.execute(
            "SELECT * FROM usuarios WHERE id = ?", (resultado_facial["usuario_id"],)
        ).fetchone()
        usuario_id = usuario["id"]
        nome = usuario["nome"]
        liberado = bool(usuario["ativo"] == 1)
        codigo_registro = usuario["codigo"]
        mensagem = f"Bem-vindo(a), {nome}."
        if resultado_facial["metodo_decisao"] == "modelo":
            mensagem += f" (decisão do modelo treinado, probabilidade {resultado_facial['probabilidade']:.0%})"

        if not liberado:
            mensagem = f"{nome} foi reconhecido, mas o cadastro está inativo."
        elif not dentro_do_horario_permitido(usuario):
            liberado = False
            mensagem = f"{nome} foi reconhecido, mas está fora do horário permitido ({usuario['hora_inicio']}–{usuario['hora_fim']})."
    conn.close()

    _registrar_acesso(codigo_registro, usuario_id, nome, liberado, "facial", resultado_facial["confianca"])
    return redirect(url_for("index", mensagem=mensagem, resultado="liberado" if liberado else "bloqueado"))


# ---------- AVALIAÇÃO DO RECONHECIMENTO (coleta com verdade conhecida) ----------

ILUMINACOES = {"boa": "Boa", "media": "Média", "fraca": "Fraca"}
ANGULOS = {"frontal": "De frente", "leve": "Levemente de lado", "perfil": "Bem de lado / inclinado"}


def _imagem_do_formulario():
    """Lê a imagem enviada por arquivo (campo foto) ou capturada pela câmera
    do navegador (campo imagem_base64). Devolve o array do OpenCV ou None."""
    foto = request.files.get("foto")
    if foto and foto.filename:
        return facial.decodificar_imagem(foto.read())
    texto = request.form.get("imagem_base64", "")
    if "," in texto:
        texto = texto.split(",", 1)[1]
    if not texto:
        return None
    try:
        return facial.decodificar_imagem(base64.b64decode(texto))
    except (ValueError, TypeError):
        return None


def _usuarios_avaliaveis(conn):
    """Usuários com consentimento ativo e pelo menos uma foto cadastrada."""
    saida = []
    for u in usuarios_reconheciveis(conn, so_ativos=False):
        qtd = len(facial.fotos_usuario(u["id"]))
        if qtd:
            saida.append({**dict(u), "qtd_fotos": qtd})
    return saida


def _situacao_ml():
    from ml import modelo_verificacao as mv
    return mv.situacao_dados(mv.carregar_avaliacoes(app.config["DB_PATH"]))


@app.route("/avaliacao", methods=["GET", "POST"])
@login_obrigatorio
def avaliacao():
    conn = get_conn()
    avaliaveis = _usuarios_avaliaveis(conn)

    if request.method == "POST":
        pessoa_real = request.form.get("pessoa_real", "")
        iluminacao = request.form.get("iluminacao", "")
        angulo = request.form.get("angulo", "")
        ids_validos = {str(u["id"]) for u in avaliaveis}
        erro = None
        if pessoa_real != "nao_cadastrada" and pessoa_real not in ids_validos:
            erro = "Escolha quem realmente está na foto."
        elif iluminacao not in ILUMINACOES or angulo not in ANGULOS:
            erro = "Informe a iluminação e o ângulo da foto."
        elif not avaliaveis:
            erro = "Cadastre pelo menos um usuário com consentimento e fotos antes de avaliar."
        imagem = None if erro else _imagem_do_formulario()
        if not erro and imagem is None:
            erro = "Envie uma foto ou capture uma imagem pela câmera."
        if erro:
            conn.close()
            flash(erro, "erro")
            return redirect(url_for("avaliacao"))

        car = facial.analisar_imagem(imagem, usuarios_reconheciveis(conn, so_ativos=False))
        del imagem  # a imagem da avaliação não é guardada: só os números abaixo
        if not car["rosto_detectado"]:
            conn.close()
            flash("Nenhum rosto foi detectado nessa imagem. Nada foi gravado.", "erro")
            return redirect(url_for("avaliacao"))
        if car["menor_distancia"] is not None and car["menor_distancia"] < 0.5:
            conn.close()
            flash("Essa imagem parece ser uma das fotos do próprio cadastro (distância praticamente zero). "
                  "Use uma foto nova, senão a avaliação fica enviesada. Nada foi gravado.", "erro")
            return redirect(url_for("avaliacao"))

        cadastrada = pessoa_real != "nao_cadastrada"
        real_id = int(pessoa_real) if cadastrada else None
        alvo = int(cadastrada and car["candidato_id"] == real_id)
        aceito = bool(car["aceito_pelo_limiar"])
        acerto = int(aceito == bool(alvo))
        conn.execute(
            """INSERT INTO avaliacoes (data_hora, usuario_real_id, pessoa_cadastrada, candidato_id,
                   menor_distancia, segunda_distancia, margem, qtd_fotos_candidato, n_comparados,
                   largura_rosto, proporcao_rosto, nitidez, brilho, contraste, distancias_json,
                   iluminacao, angulo, limiar_usado, aceito_pelo_limiar, alvo, acerto_limiar)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), real_id, int(cadastrada), car["candidato_id"],
             car["menor_distancia"], car["segunda_distancia"], car["margem"], car["qtd_fotos_candidato"],
             car["n_comparados"], car["largura_rosto"], car["proporcao_rosto"], car["nitidez"], car["brilho"],
             car["contraste"], json.dumps(car["distancias"]), iluminacao, angulo, facial.LIMIAR_CONFIANCA,
             int(aceito), alvo, acerto),
        )
        conn.commit()
        nomes = {u["id"]: u["nome"] for u in avaliaveis}
        resumo = {
            "real": nomes.get(real_id, "Pessoa não cadastrada"),
            "candidato": nomes.get(car["candidato_id"], "-"),
            "menor_distancia": car["menor_distancia"],
            "margem": car["margem"],
            "aceito": aceito,
            "alvo": alvo,
            "acerto": bool(acerto),
            "modelo": None,
        }
        pacote = carregar_modelo_verificacao()
        if pacote is not None:
            from ml import modelo_verificacao as mv
            prev = mv.prever(pacote, car)
            resumo["modelo"] = {"probabilidade": prev["probabilidade_pessoa_certa"], "decisao": prev["decisao"],
                                "acerto": (prev["decisao"] == "liberar") == bool(alvo)}
        conn.close()
        session["ultima_avaliacao"] = resumo
        flash("Avaliação gravada (a imagem foi descartada).", "sucesso")
        return redirect(url_for("avaliacao"))

    recentes = conn.execute(
        """SELECT a.*, ur.nome AS nome_real, uc.nome AS nome_candidato
           FROM avaliacoes a
           LEFT JOIN usuarios ur ON ur.id = a.usuario_real_id
           LEFT JOIN usuarios uc ON uc.id = a.candidato_id
           ORDER BY a.id DESC LIMIT 30"""
    ).fetchall()
    conn.close()
    return render_template(
        "avaliacao.html", avaliaveis=avaliaveis, recentes=recentes, situacao=_situacao_ml(),
        ultima=session.pop("ultima_avaliacao", None), iluminacoes=ILUMINACOES, angulos=ANGULOS,
        limiar=facial.LIMIAR_CONFIANCA,
    )


@app.route("/avaliacao/<int:avaliacao_id>/excluir", methods=["POST"])
@login_obrigatorio
def excluir_avaliacao(avaliacao_id):
    conn = get_conn()
    conn.execute("DELETE FROM avaliacoes WHERE id = ?", (avaliacao_id,))
    conn.commit()
    conn.close()
    flash("Avaliação excluída.", "sucesso")
    return redirect(url_for("avaliacao"))


# ---------- MODELO SUPERVISIONADO ----------

@app.route("/modelo")
@login_obrigatorio
def modelo():
    from ml import modelo_verificacao as mv
    pacote = carregar_modelo_verificacao()
    return render_template(
        "modelo.html",
        situacao=_situacao_ml(),
        metricas=mv.carregar_metricas(app.config["ML_RESULTADOS_DIR"]),
        pacote=pacote,
        usar_modelo=usar_modelo_ativado(),
        caracteristicas=mv.CARACTERISTICAS,
        descricoes=mv.DESCRICOES,
        limiar=facial.LIMIAR_CONFIANCA,
        custo_fp=mv.CUSTO_FP,
    )


@app.route("/modelo/treinar", methods=["POST"])
@login_obrigatorio
def modelo_treinar():
    from ml import modelo_verificacao as mv
    try:
        resumo = mv.treinar(app.config["DB_PATH"], app.config["ML_MODELOS_DIR"], app.config["ML_RESULTADOS_DIR"])
    except mv.DadosInsuficientes as erro:
        flash(str(erro), "erro")
        return redirect(url_for("modelo"))
    flash(f"Modelo treinado com {resumo['situacao']['total']} tentativas reais. Escolhido: "
          f"{resumo['modelo_escolhido']}.", "sucesso")
    if resumo["aviso_confiabilidade"]:
        flash(resumo["aviso_confiabilidade"], "aviso")
    return redirect(url_for("modelo"))


@app.route("/modelo/usar", methods=["POST"])
@login_obrigatorio
def modelo_usar():
    ativar = request.form.get("usar") == "1"
    if ativar and carregar_modelo_verificacao() is None:
        flash("Ainda não existe modelo treinado neste servidor. Treine antes de ativar.", "erro")
        return redirect(url_for("modelo"))
    gravar_config("usar_modelo", "1" if ativar else "0")
    flash("A decisão de acesso agora usa o modelo treinado." if ativar
          else f"A decisão de acesso voltou a usar o limiar fixo de {facial.LIMIAR_CONFIANCA}.", "sucesso")
    return redirect(url_for("modelo"))


@app.route("/modelo/figura/<nome>")
@login_obrigatorio
def modelo_figura(nome):
    if not re.fullmatch(r"[a-z0-9_]+\.png", nome):
        abort(404)
    caminho = os.path.join(app.config["ML_RESULTADOS_DIR"], nome)
    if not os.path.isfile(caminho):
        abort(404)
    return send_file(caminho, mimetype="image/png", max_age=0)


@app.route("/api/modelo")
@login_obrigatorio
def api_modelo():
    pacote = carregar_modelo_verificacao()
    return jsonify({
        "situacao_dados": _situacao_ml(),
        "modelo_disponivel": pacote is not None,
        "modelo": None if pacote is None else {
            "nome": pacote["modelo_nome"], "limiar_probabilidade": pacote["limiar"],
            "treinado_em": pacote["treinado_em"], "tentativas": pacote["n_total"], "confiavel": pacote["confiavel"],
            "caracteristicas": pacote["caracteristicas"],
        },
        "usar_modelo_na_decisao": usar_modelo_ativado(),
        "limiar_fixo": facial.LIMIAR_CONFIANCA,
    })


@app.route("/api/prever", methods=["POST"])
@login_obrigatorio
def api_prever():
    """Recebe as características de uma tentativa (ou uma imagem em base64) e
    devolve a decisão do modelo treinado: probabilidade de ser a pessoa certa,
    decisão e as características que mais pesaram. Sem modelo treinado com
    dados suficientes, responde com a decisão do limiar fixo (fallback)."""
    from ml import modelo_verificacao as mv
    dados = request.get_json(silent=True) or {}
    car = dict(dados.get("caracteristicas") or {})
    candidato = None
    if dados.get("imagem"):
        texto = dados["imagem"].split(",", 1)[-1]
        try:
            imagem = facial.decodificar_imagem(base64.b64decode(texto))
        except (ValueError, TypeError):
            imagem = None
        if imagem is None:
            return jsonify({"status": "erro", "mensagem": "Imagem inválida."}), 400
        conn = get_conn()
        usuarios_lista = usuarios_reconheciveis(conn, so_ativos=False)
        nomes = {u["id"]: u["nome"] for u in usuarios_lista}
        car = facial.analisar_imagem(imagem, usuarios_lista)
        conn.close()
        del imagem
        if not car["rosto_detectado"]:
            return jsonify({"status": "sem_rosto", "mensagem": "Nenhum rosto detectado."})
        candidato = {"id": car["candidato_id"], "nome": nomes.get(car["candidato_id"])}
        car.pop("distancias", None)
    if car.get("menor_distancia") in (None, ""):
        return jsonify({"status": "erro", "mensagem": "Informe ao menos 'menor_distancia' em 'caracteristicas', "
                                                       "ou envie uma 'imagem'."}), 400
    try:
        menor = float(car["menor_distancia"])
    except (TypeError, ValueError):
        return jsonify({"status": "erro", "mensagem": "'menor_distancia' precisa ser um número."}), 400

    resposta = {"status": "ok", "candidato": candidato,
                "caracteristicas": {c: car.get(c) for c in mv.CARACTERISTICAS},
                "limiar_fixo": {"limiar": facial.LIMIAR_CONFIANCA,
                                "decisao": "liberar" if menor <= facial.LIMIAR_CONFIANCA else "bloquear"},
                "usar_modelo_na_decisao": usar_modelo_ativado()}
    pacote = carregar_modelo_verificacao()
    if pacote is None:
        resposta["fonte"] = "limiar"
        resposta["mensagem"] = ("Ainda não há modelo treinado com dados reais suficientes. "
                                f"Usando o limiar fixo de {facial.LIMIAR_CONFIANCA} como alternativa.")
        resposta["decisao"] = resposta["limiar_fixo"]["decisao"]
        return jsonify(resposta)
    previsao = mv.prever(pacote, car)
    resposta.update(fonte="modelo", decisao=previsao["decisao"], modelo=previsao)
    if not pacote["confiavel"]:
        resposta["aviso"] = ("Modelo treinado com poucos dados (menos de "
                             f"{mv.MIN_POR_CLASSE_CONFIAVEL} tentativas por classe): resultado preliminar.")
    return jsonify(resposta)


# ---------- RELATÓRIOS ----------

@app.route("/relatorio/csv")
@login_obrigatorio
def relatorio_csv():
    conn = get_conn()
    registros = conn.execute("SELECT * FROM registros_acesso ORDER BY id DESC").fetchall()
    conn.close()

    buffer = io.StringIO()
    escritor = csv.writer(buffer)
    escritor.writerow(["Data/Hora", "Método", "Código", "Nome", "Status", "Confiança"])
    for r in registros:
        escritor.writerow([
            r["data_hora"],
            "Facial" if r["metodo"] == "facial" else "Código",
            r["codigo"] or "—",
            r["nome"],
            "Liberado" if r["liberado"] else "Negado",
            f"{r['confianca']:.1f}" if r["confianca"] is not None else "—",
        ])

    nome_arquivo = f"relatorio_acessos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        "﻿" + buffer.getvalue(),  # BOM: o Excel abre os acentos certinho
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={nome_arquivo}"},
    )


# cor principal do tema do SIGA (#2563EB), usada no cabeçalho da tabela do PDF
COR_PRIMARIA_RGB = (37, 99, 235)


@app.route("/relatorio/pdf")
@login_obrigatorio
def relatorio_pdf():
    from fpdf import FPDF

    conn = get_conn()
    registros = conn.execute("SELECT * FROM registros_acesso ORDER BY id DESC").fetchall()
    conn.close()

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 10, "SIGA - Relatório de Acessos", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(
        0, 8,
        f"Sistema Integrado de Gestão de Acesso - gerado em {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"
        f" - {len(registros)} registros",
        new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(4)

    colunas = ["Data/Hora", "Método", "Código", "Nome", "Status", "Confiança"]
    larguras = [38, 22, 28, 70, 25, 25]

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(*COR_PRIMARIA_RGB)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_text_color(255, 255, 255)
    for coluna, largura in zip(colunas, larguras):
        pdf.cell(largura, 8, coluna, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(15, 23, 42)
    for i, r in enumerate(registros):
        if i % 2 == 0:
            pdf.set_fill_color(248, 250, 252)
        else:
            pdf.set_fill_color(255, 255, 255)
        linha = [
            r["data_hora"],
            "Facial" if r["metodo"] == "facial" else "Código",
            (r["codigo"] or "-"),
            _texto_pdf(r["nome"] or "-"),
            "Liberado" if r["liberado"] else "Negado",
            f"{r['confianca']:.1f}" if r["confianca"] is not None else "-",
        ]
        for valor, largura in zip(linha, larguras):
            pdf.cell(largura, 7, _texto_pdf(str(valor))[:40], border=1, fill=True)
        pdf.ln()

    nome_arquivo = f"relatorio_acessos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    saida = bytes(pdf.output())
    return Response(
        saida,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={nome_arquivo}"},
    )


def _texto_pdf(texto):
    """A fonte padrão do FPDF (Helvetica) só aceita caracteres latin-1.
    Acentos do português funcionam; o que estiver fora (travessão, emoji)
    é trocado por um equivalente simples. O banco continua com o original."""
    texto = texto.replace("—", "-").replace("–", "-")
    return texto.encode("latin-1", "replace").decode("latin-1")


# ---------- API (útil pra testar sem HTML) ----------

@app.route("/api/registros")
@login_obrigatorio
def api_registros():
    conn = get_conn()
    registros = conn.execute(
        "SELECT * FROM registros_acesso ORDER BY id DESC LIMIT 50"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in registros])


# ---------- PÁGINAS PÚBLICAS (privacidade, licença e autores) ----------
# Ficam sem login de propósito: qualquer pessoa cujo rosto seja cadastrado
# precisa conseguir ler a política antes de dar o consentimento.

@app.route("/privacidade")
def privacidade():
    return render_template("privacidade.html", autores=AUTORES, instituicao=INSTITUICAO)


@app.route("/licenca")
def licenca():
    return render_template(
        "licenca.html", autores=AUTORES, instituicao=INSTITUICAO, ano=ANO_PROJETO
    )


@app.route("/saude")
def saude():
    """Rota simples que a plataforma de deploy usa para saber se o app está no ar."""
    return jsonify({"status": "ok"})


inicializar()


if __name__ == "__main__":
    # Rodando local (py app.py). O depurador do Flask fica DESLIGADO, a não
    # ser que SIGA_DEBUG=1: com ele ligado e o servidor aberto na rede
    # (host 0.0.0.0), qualquer pessoa na mesma rede poderia executar código
    # no computador pela página de erro do Werkzeug.
    #
    # ssl_context="adhoc" gera um certificado HTTPS autoassinado na hora,
    # necessário pro navegador do celular liberar a câmera pela rede local.
    # O navegador avisa que o certificado não é confiável; isso é esperado.
    # No deploy isso NÃO é usado: o app roda com gunicorn e a plataforma já
    # entrega HTTPS de verdade.
    debug = _env_bool("SIGA_DEBUG", False)
    usar_https = _env_bool("SIGA_HTTPS_LOCAL", True)
    porta = int(os.environ.get("PORT", 5000))
    host = os.environ.get("SIGA_HOST", "0.0.0.0")
    # threaded=True: atende várias requisições ao mesmo tempo (o celular
    # enviando quadros e o computador recebendo o fluxo contínuo).
    app.run(debug=debug, host=host, port=porta, ssl_context="adhoc" if usar_https else None, threaded=True)
