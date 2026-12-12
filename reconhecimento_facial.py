"""
Módulo de reconhecimento facial do SIGA.

Usa OpenCV:
- Haar Cascade para DETECTAR o rosto na foto (achar onde está o rosto)
- LBPH (Local Binary Patterns Histograms) para RECONHECER de quem é o rosto,
  comparando com as fotos cadastradas dos usuários autorizados.

Cada usuário pode ter VÁRIAS fotos cadastradas (recomendado: 2 a 5, em
ângulos/iluminação diferentes). Com uma foto só, o LBPH não tem referência
suficiente pra diferenciar rostos parecidos e acaba "reconhecendo" pessoas
que não deveria (falso positivo).

Onde as fotos ficam: em dados_biometricos/rostos/<usuario_id>/, FORA da pasta
static. Assim o Flask não serve essas imagens publicamente; a miniatura do
painel é entregue por uma rota que exige login (ver app.py).

Desempenho: o "modelo" LBPH de cada foto de referência é só um histograma de
padrões binários locais. Ele é calculado UMA vez por foto e guardado em
memória, por usuário (ver _cache_usuarios). A cada quadro da câmera, só o
rosto do quadro tem o histograma calculado, e a distância até cada
referência é a mesma conta que o LBPHFaceRecognizer.predict() do OpenCV faz
por dentro (compareHist com HISTCMP_CHISQR_ALT). O resultado numérico é
idêntico ao de treinar um reconhecedor por foto, só que sem repetir o
trabalho. O cache guarda histogramas, não imagens, e é refeito quando as
fotos daquela pessoa mudam (cadastro, nova foto, exclusão, revogação).
"""
import os
import uuid
import shutil
import threading
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Pasta das fotos cadastradas. Pode ser trocada por app.py (configurar_pasta)
# para apontar para outro lugar, por exemplo um disco persistente no deploy
# ou uma pasta temporária nos testes.
ROSTOS_DIR = os.path.join(BASE_DIR, "dados_biometricos", "rostos")

_cascade_path = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
face_detector = cv2.CascadeClassifier(_cascade_path)

TAMANHO_PADRAO = (200, 200)

# Extensões aceitas no upload. O conteúdo também é conferido (abaixo), porque
# a extensão sozinha pode ser falsificada.
EXTENSOES_PERMITIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Limiar da distância MÉDIA (não da mínima, ver _distancia_media abaixo).
# Nos testes manuais do Ciclo 2, rostos genuínos ficaram na faixa de ~38 a 60
# e uma pessoa diferente na faixa de ~57 a 63. AINDA HÁ SOBREPOSIÇÃO: não
# existe limiar perfeito com LBPH e poucas fotos por pessoa. A tela Avaliação
# coleta tentativas reais e o treino (ml/modelo_verificacao.py) mede a taxa de
# falsa aceitação e de falsa rejeição para vários limiares.
LIMIAR_CONFIANCA = 58


def configurar_pasta(pasta_rostos):
    """Troca a pasta onde as fotos cadastradas ficam guardadas."""
    global ROSTOS_DIR
    ROSTOS_DIR = pasta_rostos
    os.makedirs(ROSTOS_DIR, exist_ok=True)


def detectar_rosto(imagem):
    """Acha o maior rosto da imagem. Devolve (rosto_200x200_cinza, recorte_original_cinza,
    (x, y, w, h)) ou None se não houver rosto."""
    if imagem is None:
        return None

    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    rostos = face_detector.detectMultiScale(
        cinza, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(rostos) == 0:
        return None

    x, y, w, h = (int(v) for v in max(rostos, key=lambda r: r[2] * r[3]))
    recorte = cinza[y:y + h, x:x + w]
    return cv2.resize(recorte, TAMANHO_PADRAO), recorte, (x, y, w, h)


def extrair_rosto_de_imagem(imagem):
    """Recebe uma imagem já carregada (array BGR do OpenCV) e devolve o
    maior rosto encontrado nela, em escala de cinza e redimensionado.
    Devolve None se nenhum rosto for encontrado."""
    achado = detectar_rosto(imagem)
    return None if achado is None else achado[0]


def extrair_rosto(caminho_imagem):
    """Lê uma imagem do disco e extrai o maior rosto nela."""
    if not os.path.isfile(caminho_imagem):
        return None
    return extrair_rosto_de_imagem(cv2.imread(caminho_imagem))


def qualidade_rosto(recorte, caixa, imagem):
    """Medidas simples de qualidade do rosto detectado:
    - largura do rosto em pixels e proporção em relação à largura da imagem;
    - nitidez: variância do Laplaciano (foto tremida ou desfocada dá valor baixo);
    - brilho médio e contraste (desvio padrão) dos tons de cinza do rosto."""
    _, _, w, _ = caixa
    return {
        "largura_rosto": float(w),
        "proporcao_rosto": float(w) / float(imagem.shape[1]),
        "nitidez": float(cv2.Laplacian(recorte, cv2.CV_64F).var()),
        "brilho": float(np.mean(recorte)),
        "contraste": float(np.std(recorte)),
    }


def decodificar_imagem(binario):
    """Transforma os bytes de um arquivo enviado em uma imagem do OpenCV.
    Devolve None se os bytes não forem uma imagem válida."""
    if not binario:
        return None
    buffer = np.frombuffer(binario, dtype=np.uint8)
    try:
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _pasta_usuario(usuario_id, criar=True):
    pasta = os.path.join(ROSTOS_DIR, str(int(usuario_id)))
    if criar:
        os.makedirs(pasta, exist_ok=True)
    return pasta


def salvar_foto_usuario(usuario_id, arquivo_upload):
    """Valida e salva uma nova foto do usuário.

    Regras:
    - a extensão precisa ser de imagem;
    - o conteúdo precisa abrir como imagem no OpenCV;
    - precisa haver um rosto detectável na foto.

    A foto é gravada de novo como JPEG (isso descarta metadados como a
    localização GPS que o celular costuma colocar no arquivo) e recebe um
    nome único (uuid), então nunca sobrescreve outra foto.

    Devolve (True, caminho) se deu certo, ou (False, mensagem_de_erro).
    """
    nome_original = arquivo_upload.filename or "foto"
    extensao = os.path.splitext(nome_original)[1].lower()
    if extensao not in EXTENSOES_PERMITIDAS:
        return False, f"O arquivo '{nome_original}' não é uma imagem aceita (use JPG ou PNG)."

    imagem = decodificar_imagem(arquivo_upload.read())
    if imagem is None:
        return False, f"O arquivo '{nome_original}' não pôde ser lido como imagem."

    if extrair_rosto_de_imagem(imagem) is None:
        return False, (
            f"Nenhum rosto foi detectado em '{nome_original}'. Use uma foto de frente, "
            "nítida e com boa iluminação."
        )

    pasta = _pasta_usuario(usuario_id)
    caminho = os.path.join(pasta, f"{uuid.uuid4().hex}.jpg")
    cv2.imwrite(caminho, imagem, [cv2.IMWRITE_JPEG_QUALITY, 92])
    invalidar_cache_usuario(usuario_id)
    return True, caminho


def fotos_usuario(usuario_id):
    """Lista os caminhos de todas as fotos cadastradas de um usuário, da mais
    antiga para a mais nova."""
    pasta = _pasta_usuario(usuario_id, criar=False)
    if not os.path.isdir(pasta):
        return []
    arquivos = [
        os.path.join(pasta, f) for f in os.listdir(pasta)
        if os.path.splitext(f)[1].lower() in EXTENSOES_PERMITIDAS
    ]
    return sorted(arquivos, key=os.path.getmtime)


def caminho_foto_usuario(usuario_id):
    """Primeira foto cadastrada do usuário (usada como miniatura no painel),
    ou None se não tiver nenhuma."""
    fotos = fotos_usuario(usuario_id)
    return fotos[0] if fotos else None


def apagar_fotos_usuario(usuario_id):
    """Apaga do disco TODAS as fotos de um usuário (direito de eliminação,
    LGPD art. 18). Devolve quantas fotos foram apagadas."""
    invalidar_cache_usuario(usuario_id)  # tira da memória os histogramas dessa pessoa
    pasta = _pasta_usuario(usuario_id, criar=False)
    if not os.path.isdir(pasta):
        return 0
    quantidade = len(os.listdir(pasta))
    shutil.rmtree(pasta)
    invalidar_cache_usuario(usuario_id)
    return quantidade


# ----------------------------------------------------------------------------
# comparação LBPH com cache por usuário
# ----------------------------------------------------------------------------

def histograma_lbph(rosto):
    """Histograma LBPH de um rosto 200x200 (o mesmo que o LBPHFaceRecognizer
    guarda internamente quando é treinado com essa imagem)."""
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    reconhecedor.train([rosto], np.array([0]))
    return reconhecedor.getHistograms()[0]


def comparar_histogramas(hist_referencia, hist_teste):
    """A mesma distância que o predict() do LBPH calcula."""
    return float(cv2.compareHist(hist_referencia, hist_teste, cv2.HISTCMP_CHISQR_ALT))


def distancia_lbph(rosto_a, rosto_b):
    """Distância LBPH entre dois rostos já extraídos (menor = mais parecido),
    do jeito original: treina um reconhecedor com rosto_b e prevê rosto_a.
    Fica aqui como referência; os testes conferem que o caminho rápido dá
    exatamente o mesmo número."""
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    reconhecedor.train([rosto_b], np.array([0]))
    _, distancia = reconhecedor.predict(rosto_a)
    return float(distancia)


# usuario_id -> {"assinatura": ..., "histogramas": [...]}
_cache_usuarios = {}
_trava_cache = threading.Lock()  # o servidor atende vários quadros ao mesmo tempo


def invalidar_cache_usuario(usuario_id=None):
    """Esquece os histogramas de um usuário (ou de todos, sem argumento).
    Chamado ao salvar ou apagar fotos; o próximo quadro recalcula."""
    with _trava_cache:
        if usuario_id is None:
            _cache_usuarios.clear()
        else:
            _cache_usuarios.pop(int(usuario_id), None)


def _assinatura_fotos(usuario_id):
    """Nome, data de modificação e tamanho de cada foto da pasta do usuário.
    Só lê os metadados do diretório (não abre as imagens). Se qualquer foto
    mudar por outro caminho, a assinatura muda e o cache é refeito."""
    pasta = _pasta_usuario(usuario_id, criar=False)
    try:
        with os.scandir(pasta) as itens:
            return tuple(sorted(
                (e.name, e.stat().st_mtime_ns, e.stat().st_size) for e in itens
                if os.path.splitext(e.name)[1].lower() in EXTENSOES_PERMITIDAS
            ))
    except FileNotFoundError:
        return ()


def _histogramas_usuario(usuario_id):
    """Histogramas das fotos de referência do usuário, na mesma ordem de
    fotos_usuario(). Calcula só quando as fotos mudaram."""
    usuario_id = int(usuario_id)
    assinatura = _assinatura_fotos(usuario_id)
    with _trava_cache:
        item = _cache_usuarios.get(usuario_id)
        if item is not None and item["assinatura"] == assinatura:
            return item["histogramas"]
    histogramas = []
    for foto in fotos_usuario(usuario_id):
        rosto = extrair_rosto(foto)
        if rosto is not None:
            histogramas.append(histograma_lbph(rosto))
    with _trava_cache:
        _cache_usuarios[usuario_id] = {"assinatura": assinatura, "histogramas": histogramas}
    return histogramas


def distancias_por_usuario(rosto_teste, usuarios):
    """Distância MÉDIA do rosto de teste até as fotos de cada usuário.
    Com poucas fotos, o vizinho mais próximo pode dar uma distância baixa por
    coincidência; a média é mais difícil de "enganar".
    Devolve lista [(usuario_id, distancia_media, qtd_fotos_validas)]."""
    hist_teste = None
    saida = []
    for usuario in usuarios:
        referencias = _histogramas_usuario(usuario["id"])
        if not referencias:
            continue
        if hist_teste is None:
            hist_teste = histograma_lbph(rosto_teste)  # uma vez por quadro
        distancias = [comparar_histogramas(h, hist_teste) for h in referencias]
        saida.append((usuario["id"], float(np.mean(distancias)), len(referencias)))
    return saida


def analisar_imagem(imagem, usuarios, limiar=None):
    """Roda a detecção e a comparação e devolve TODAS as características da
    tentativa (usadas pela decisão, pela tela de avaliação e pelo modelo):

    rosto_detectado, candidato_id (usuário mais parecido), menor_distancia,
    segunda_distancia, margem (segunda - menor), qtd_fotos_candidato,
    n_comparados, distancias {usuario_id: distância}, largura_rosto,
    proporcao_rosto, nitidez, brilho, contraste e aceito_pelo_limiar.

    A imagem não é guardada em lugar nenhum: só os números saem daqui."""
    if limiar is None:
        limiar = LIMIAR_CONFIANCA
    achado = detectar_rosto(imagem)
    if achado is None:
        return {"rosto_detectado": False}
    rosto, recorte, caixa = achado
    resultado = {"rosto_detectado": True, "caixa": tuple(int(v) for v in caixa),
                 **qualidade_rosto(recorte, caixa, imagem)}

    dist = sorted(distancias_por_usuario(rosto, usuarios), key=lambda d: d[1])
    resultado["n_comparados"] = len(dist)
    resultado["distancias"] = {int(uid): round(d, 3) for uid, d, _ in dist}
    if not dist:
        resultado.update(candidato_id=None, menor_distancia=None, segunda_distancia=None,
                         margem=None, qtd_fotos_candidato=0, aceito_pelo_limiar=False)
        return resultado
    candidato_id, menor, qtd = dist[0]
    segunda = dist[1][1] if len(dist) > 1 else None
    resultado.update(
        candidato_id=int(candidato_id),
        menor_distancia=float(menor),
        segunda_distancia=None if segunda is None else float(segunda),
        margem=None if segunda is None else float(segunda - menor),
        qtd_fotos_candidato=int(qtd),
        aceito_pelo_limiar=bool(menor <= limiar),
    )
    return resultado


def reconhecer(caminho_imagem_teste, usuarios):
    """Igual a reconhecer_rosto(), mas recebe o caminho de um arquivo."""
    rosto_teste = extrair_rosto(caminho_imagem_teste)
    return reconhecer_rosto(rosto_teste, usuarios)


def reconhecer_imagem(imagem, usuarios):
    """Igual a reconhecer_rosto(), mas recebe a imagem inteira (array BGR)."""
    return reconhecer_rosto(extrair_rosto_de_imagem(imagem), usuarios)


def reconhecer_rosto(rosto_teste, usuarios, limiar=None):
    """
    Compara o rosto de teste com as fotos de todos os usuários informados.

    usuarios: lista de linhas do banco (precisa ter 'id')

    Retorna:
    {
        "rosto_detectado": bool,
        "usuario_id": int | None,
        "confianca": float | None,   # distância média; menor = mais parecido
    }
    """
    if limiar is None:
        limiar = LIMIAR_CONFIANCA

    if rosto_teste is None:
        return {"rosto_detectado": False, "usuario_id": None, "confianca": None}

    candidatos = [(uid, d) for uid, d, _ in distancias_por_usuario(rosto_teste, usuarios)]

    if not candidatos:
        # ninguém tem foto cadastrada ainda pra comparar
        return {"rosto_detectado": True, "usuario_id": None, "confianca": None}

    usuario_id, melhor_distancia = min(candidatos, key=lambda c: c[1])

    if melhor_distancia <= limiar:
        return {"rosto_detectado": True, "usuario_id": usuario_id, "confianca": melhor_distancia}

    return {"rosto_detectado": True, "usuario_id": None, "confianca": melhor_distancia}
