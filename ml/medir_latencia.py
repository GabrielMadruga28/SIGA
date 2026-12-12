"""
Mede a câmera da sala com o SIGA rodando de verdade (servidor ligado).

MODO 1, observar (o que vale para o documento): deixe o celular na tela
"Abrir câmera" da sala, com uma pessoa na frente da câmera, e rode no
computador:

    py ml/medir_latencia.py observar --url https://localhost:5000 --sala 1 --segundos 60

O script entra com o admin, lê a cada segundo as medidas que o próprio
servidor registra (quadros analisados por segundo, tempo de análise no
servidor e o tempo "quadro até resultado" medido pelo celular) e mostra as
medianas no fim. Só lê números; não grava nada.

MODO 2, simular: o próprio computador faz o papel do celular e envia quadros
(uma foto sua, com --foto, ou uma textura sorteada) com o mesmo laço
adaptativo do celular. Mede a ida e volta pela rede local (ou pela própria
máquina, se a URL for localhost). Não substitui o teste com o celular.

    py ml/medir_latencia.py simular --url https://localhost:5000 --sala 1 --segundos 30

Atenção: no modo simular, cada quadro com rosto reconhecido gera eventos e
alertas na sala, como qualquer quadro do celular. Use uma sala de teste.

A senha é pedida no terminal (ou use a variável SIGA_SENHA). O certificado
autoassinado do servidor local é aceito sem verificação.
"""
import argparse
import getpass
import http.cookiejar
import json
import os
import re
import ssl
import statistics
import sys
import time
import urllib.parse
import urllib.request


def _cliente(url_base):
    contexto = ssl.create_default_context()
    contexto.check_hostname = False
    contexto.verify_mode = ssl.CERT_NONE   # certificado autoassinado do servidor local
    abridor = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
        urllib.request.HTTPSHandler(context=contexto),
    )
    # em HTTPS, a proteção CSRF confere se a requisição veio do próprio site
    abridor.addheaders = [("Referer", url_base + "/")]
    return abridor


def entrar(abridor, url, usuario, senha):
    html = abridor.open(url + "/login", timeout=15).read().decode("utf-8")
    token = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html) or \
        re.search(r'name="csrf-token" content="([^"]+)"', html)
    if not token:
        sys.exit("Não achei o token CSRF na página de login.")
    token = token.group(1)
    dados = urllib.parse.urlencode({"usuario": usuario, "senha": senha, "csrf_token": token}).encode()
    resposta = abridor.open(url + "/login", data=dados, timeout=15)
    if resposta.geturl().rstrip("/").endswith("/login"):
        sys.exit("Usuário ou senha incorretos.")
    pagina = abridor.open(url + "/", timeout=15).read().decode("utf-8")
    token = re.search(r'name="csrf-token" content="([^"]+)"', pagina)
    return token.group(1) if token else None


def _mediana(valores):
    valores = [v for v in valores if v is not None]
    return round(statistics.median(valores), 1) if valores else None


def observar(abridor, url, sala, segundos):
    print(f"Observando a sala {sala} por {segundos} s. Deixe o celular transmitindo com alguém na frente da câmera.")
    qps, proc, ida_volta, sem_sinal = [], [], [], 0
    fim = time.time() + segundos
    while time.time() < fim:
        estado = json.loads(abridor.open(f"{url}/salas/{sala}/status_ao_vivo", timeout=10).read())
        d = estado.get("desempenho") or {}
        if not estado.get("tem_sinal"):
            sem_sinal += 1
        elif d.get("quadros_por_segundo"):
            qps.append(d["quadros_por_segundo"])
            proc.append(d.get("processamento_ms_mediana"))
            ida_volta.append(d.get("ida_volta_ms_mediana"))
        print(f"\r  amostras com sinal: {len(qps)}  sem sinal: {sem_sinal}   ", end="", flush=True)
        time.sleep(1)
    print()
    if not qps:
        print("Nenhuma medida: o celular não enviou quadros para essa sala durante a observação.")
        return
    print(f"Quadros analisados por segundo (mediana): {_mediana(qps)}")
    print(f"Tempo de análise no servidor (mediana):   {_mediana(proc)} ms")
    print(f"Quadro até resultado, medido no celular:  {_mediana(ida_volta)} ms")
    print(f"Segundos sem sinal durante a observação:  {sem_sinal}")


def _quadro_jpeg(foto):
    import cv2
    import numpy as np
    if foto:
        imagem = cv2.imread(foto)
        if imagem is None:
            sys.exit(f"Não consegui abrir {foto}.")
    else:
        rng = np.random.default_rng(0)
        imagem = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
    escala = min(1.0, 640 / imagem.shape[1])
    imagem = cv2.resize(imagem, None, fx=escala, fy=escala)
    return cv2.imencode(".jpg", imagem, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()


def simular(abridor, url, sala, segundos, token, foto, intervalo_min_ms):
    quadro = _quadro_jpeg(foto)
    print(f"Enviando quadros de {len(quadro) // 1024} KB para a sala {sala} por {segundos} s "
          f"(intervalo mínimo {intervalo_min_ms} ms, um envio por vez).")
    idas, proc, status, anterior = [], [], {}, None
    inicio_total = time.time()
    while time.time() - inicio_total < segundos:
        inicio = time.perf_counter()
        cabecalhos = {"Content-Type": "image/jpeg", "X-CSRFToken": token or ""}
        if anterior is not None:
            cabecalhos["X-SIGA-Ida-Volta-Ms"] = str(round(anterior))
        pedido = urllib.request.Request(f"{url}/salas/{sala}/analisar_frame", data=quadro, headers=cabecalhos)
        try:
            dados = json.loads(abridor.open(pedido, timeout=10).read())
        except Exception as erro:  # noqa: BLE001
            print("Falha:", erro)
            time.sleep(1)
            continue
        anterior = (time.perf_counter() - inicio) * 1000
        idas.append(anterior)
        proc.append(dados.get("processamento_ms"))
        status[dados.get("status")] = status.get(dados.get("status"), 0) + 1
        falta = intervalo_min_ms / 1000 - (time.perf_counter() - inicio)
        if falta > 0:
            time.sleep(falta)
    duracao = time.time() - inicio_total
    print(f"Quadros enviados e respondidos: {len(idas)} em {duracao:.1f} s "
          f"({len(idas) / duracao:.2f} quadros analisados por segundo)")
    print(f"Ida e volta (quadro até resultado): mediana {_mediana(idas)} ms | "
          f"mín {min(idas):.1f} | máx {max(idas):.1f}")
    print(f"Tempo de análise no servidor: mediana {_mediana(proc)} ms")
    print(f"Respostas: {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modo", choices=["observar", "simular"])
    parser.add_argument("--url", default="https://localhost:5000")
    parser.add_argument("--sala", type=int, required=True)
    parser.add_argument("--segundos", type=int, default=60)
    parser.add_argument("--usuario", default="admin")
    parser.add_argument("--foto", help="(simular) imagem a enviar como quadro")
    parser.add_argument("--intervalo", type=int, default=400, help="(simular) intervalo mínimo em ms")
    args = parser.parse_args()

    # No Windows, "localhost" tenta primeiro o IPv6 (::1), mas o servidor
    # escuta só em IPv4; cada conexão nova perderia ~2 s nessa tentativa.
    url = args.url.rstrip("/").replace("://localhost", "://127.0.0.1")
    senha = os.environ.get("SIGA_SENHA") or getpass.getpass(f"Senha de {args.usuario}: ")
    abridor = _cliente(url)
    token = entrar(abridor, url, args.usuario, senha)
    if args.modo == "observar":
        observar(abridor, url, args.sala, args.segundos)
    else:
        simular(abridor, url, args.sala, args.segundos, token, args.foto, args.intervalo)


if __name__ == "__main__":
    main()
