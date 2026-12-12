"""
Mede quanto tempo o SIGA leva para analisar UM quadro da câmera
(detecção do rosto + comparação LBPH com todos os usuários).

Não precisa de celular nem de servidor rodando: chama o módulo de
reconhecimento direto, num diretório temporário que é apagado no fim.
Nada é gravado no banco nem na pasta de fotos do projeto.

Dois modos:

1) Sintético (padrão), para comparar versões do código:
       py -m ml.medir_desempenho --usuarios 5 --fotos 4
   As "fotos" são texturas geradas por sorteio, NÃO são rostos. O detector
   Haar roda de verdade sobre um quadro de 640x480 (para entrar no tempo),
   mas o "rosto" usado na comparação é o centro da imagem. Serve para medir
   TEMPO, nunca para medir acerto.

2) Com fotos reais (que você tem no computador, com consentimento):
       py -m ml.medir_desempenho --pasta C:/caminho/fotos_teste
   A pasta deve ter uma subpasta por pessoa. A última foto da primeira pessoa
   vira o "quadro" e as outras viram referências. As fotos não são copiadas
   para o projeto.

Opção --salvar arquivo.json grava as distâncias calculadas, para conferir
que duas versões do código dão exatamente o mesmo resultado.
"""
import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reconhecimento_facial as facial  # noqa: E402


def _detectar_sintetico(imagem):
    """Roda o detector Haar de verdade (para o tempo contar), mas devolve o
    centro da imagem como se fosse o rosto, porque texturas não têm rosto."""
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    facial.face_detector.detectMultiScale(cinza, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    h, w = cinza.shape
    x, y, lw, lh = w // 4, h // 4, w // 2, h // 2
    recorte = cinza[y:y + lh, x:x + lw]
    return cv2.resize(recorte, facial.TAMANHO_PADRAO), recorte, (x, y, lw, lh)


def _textura(rng, base=None, ruido=25):
    if base is None:
        base = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
    variacao = rng.normal(0, ruido, base.shape)
    return np.clip(base.astype(float) + variacao, 0, 255).astype(np.uint8), base


def preparar_sintetico(pasta, n_usuarios, n_fotos, semente=0):
    rng = np.random.default_rng(semente)
    facial.detectar_rosto = _detectar_sintetico
    usuarios, bases = [], []
    for uid in range(1, n_usuarios + 1):
        os.makedirs(os.path.join(pasta, str(uid)))
        _, base = _textura(rng)
        bases.append(base)
        for i in range(n_fotos):
            foto, _ = _textura(rng, base)
            cv2.imwrite(os.path.join(pasta, str(uid), f"ref{i}.jpg"), foto)
        usuarios.append({"id": uid})
    quadro, _ = _textura(rng, bases[0])
    return usuarios, quadro


def preparar_real(pasta_origem, pasta):
    pessoas = sorted(d for d in os.listdir(pasta_origem) if os.path.isdir(os.path.join(pasta_origem, d)))
    if not pessoas:
        sys.exit("A pasta precisa ter uma subpasta por pessoa.")
    usuarios, quadro = [], None
    for uid, nome in enumerate(pessoas, start=1):
        arquivos = sorted(f for f in os.listdir(os.path.join(pasta_origem, nome))
                          if os.path.splitext(f)[1].lower() in facial.EXTENSOES_PERMITIDAS)
        if uid == 1:
            quadro = cv2.imread(os.path.join(pasta_origem, nome, arquivos[-1]))
            arquivos = arquivos[:-1]
        os.makedirs(os.path.join(pasta, str(uid)))
        for f in arquivos:
            shutil.copy(os.path.join(pasta_origem, nome, f), os.path.join(pasta, str(uid), f))
        usuarios.append({"id": uid})
    return usuarios, quadro


def medir(usuarios, quadro, repeticoes, aquecimento=3):
    for _ in range(aquecimento):  # primeira rodada enche os caches, como num servidor já em uso
        facial.analisar_imagem(quadro, usuarios)
    tempos = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        resultado = facial.analisar_imagem(quadro, usuarios)
        tempos.append((time.perf_counter() - inicio) * 1000)
    cinza = cv2.cvtColor(quadro, cv2.COLOR_BGR2GRAY)
    deteccao = []
    for _ in range(repeticoes):
        inicio = time.perf_counter()
        facial.face_detector.detectMultiScale(cinza, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        deteccao.append((time.perf_counter() - inicio) * 1000)
    return tempos, deteccao, resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usuarios", type=int, default=5)
    parser.add_argument("--fotos", type=int, default=4, help="fotos de referência por usuário")
    parser.add_argument("--repeticoes", type=int, default=30)
    parser.add_argument("--pasta", help="pasta com fotos reais (uma subpasta por pessoa)")
    parser.add_argument("--salvar", help="grava as distâncias num JSON para comparar versões")
    args = parser.parse_args()

    temporaria = tempfile.mkdtemp(prefix="siga_medicao_")
    try:
        facial.configurar_pasta(temporaria)
        if args.pasta:
            usuarios, quadro = preparar_real(args.pasta, temporaria)
            modo = "fotos reais"
        else:
            usuarios, quadro = preparar_sintetico(temporaria, args.usuarios, args.fotos)
            modo = "sintético (texturas, não rostos)"
        total_fotos = sum(len(facial.fotos_usuario(u["id"])) for u in usuarios)
        tempos, deteccao, resultado = medir(usuarios, quadro, args.repeticoes)
    finally:
        shutil.rmtree(temporaria, ignore_errors=True)

    print(f"Modo: {modo}")
    print(f"Quadro: {quadro.shape[1]}x{quadro.shape[0]} | usuários: {len(usuarios)} | fotos de referência: {total_fotos}")
    print(f"Repetições: {len(tempos)} (depois de 3 de aquecimento)")
    print(f"Tempo por quadro (análise completa): mediana {statistics.median(tempos):.1f} ms | "
          f"média {statistics.mean(tempos):.1f} ms | mín {min(tempos):.1f} | máx {max(tempos):.1f}")
    print(f"  só a detecção Haar no quadro:     mediana {statistics.median(deteccao):.1f} ms")
    if resultado.get("rosto_detectado"):
        print(f"Menor distância: {resultado.get('menor_distancia')} | margem: {resultado.get('margem')}")
    if args.salvar:
        with open(args.salvar, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in resultado.items()}, f, indent=2, default=float)
        print("Resultado salvo em", args.salvar)


if __name__ == "__main__":
    main()
