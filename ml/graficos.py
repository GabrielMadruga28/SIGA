"""Gráficos usados nos relatórios do modelo e da avaliação do LBPH.

Padrão visual: uma cor principal (o azul do SIGA) para magnitudes, cinza para
o que é só referência, laranja tracejado quando há uma segunda série, grade
discreta e rótulos escritos direto no gráfico (não dependem só da cor).
"""
import matplotlib

matplotlib.use("Agg")  # gera arquivos sem abrir janela (funciona no servidor)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

AZUL = "#2563EB"
LARANJA = "#F47230"
CINZA = "#94A3B8"
TEXTO = "#0F172A"
TEXTO_2 = "#64748B"
GRADE = "#E7E7E7"
EIXO = "#C2C2C2"
RAMPA_AZUL = LinearSegmentedColormap.from_list("siga_azul", ["#F8FAFC", "#B6D5F8", "#519CED", "#1B64BE", "#0E3D7E"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.edgecolor": EIXO,
    "axes.labelcolor": TEXTO,
    "axes.titlecolor": TEXTO,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2,
    "axes.grid": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def _grade_y(ax):
    ax.yaxis.grid(True, color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def _grade_x(ax):
    ax.xaxis.grid(True, color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def salvar(fig, caminho):
    fig.savefig(caminho)
    plt.close(fig)


def comparacao_modelos(nomes, valores, destaque, caminho, titulo, rotulo_x="F1 macro (validação)"):
    """Barras horizontais: um valor por modelo; o escolhido em azul, os demais em cinza."""
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(nomes) + 1.2))
    y = np.arange(len(nomes))
    cores = [AZUL if n == destaque else CINZA for n in nomes]
    ax.barh(y, valores, color=cores, height=0.55, edgecolor="white", linewidth=2)
    for yi, v in zip(y, valores):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", color=TEXTO, fontsize=9)
    ax.set_yticks(y, nomes)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(rotulo_x)
    ax.set_title(titulo, loc="left")
    _grade_x(ax)
    salvar(fig, caminho)


def matriz_confusao(matriz, classes, caminho, titulo):
    matriz = np.asarray(matriz)
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 2.6, 1.0 * len(classes) + 1.8))
    ax.imshow(matriz, cmap=RAMPA_AZUL, vmin=0, vmax=max(1, matriz.max()))
    limite = matriz.max() * 0.55
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if matriz[i, j] > limite else TEXTO)
    ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title(titulo, loc="left")
    for lado in ax.spines.values():
        lado.set_visible(False)
    salvar(fig, caminho)


def importancia(nomes, valores, desvios, caminho, titulo):
    ordem = np.argsort(valores)[::-1][:12]
    nomes = [nomes[i] for i in ordem]
    valores = [valores[i] for i in ordem]
    desvios = [desvios[i] for i in ordem]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(nomes) + 1.3))
    y = np.arange(len(nomes))
    ax.barh(y, valores, xerr=desvios, color=AZUL, height=0.55, edgecolor="white", linewidth=2,
            error_kw={"ecolor": TEXTO_2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y, nomes)
    ax.invert_yaxis()
    ax.axvline(0, color=EIXO, linewidth=1)
    ax.set_xlabel("Queda média do F1 macro ao embaralhar a variável")
    ax.set_title(titulo, loc="left")
    _grade_x(ax)
    salvar(fig, caminho)


def curva_roc(fpr, tpr, auc, caminho, titulo, ponto=None):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=CINZA, linewidth=1, linestyle=":")
    ax.text(0.62, 0.55, "sorteio", color=TEXTO_2, fontsize=8, rotation=38)
    ax.plot(fpr, tpr, color=AZUL, linewidth=2)
    ax.text(0.55, 0.12, f"AUC = {auc:.3f}", color=TEXTO, fontsize=10)
    if ponto is not None:
        ax.scatter([ponto[0]], [ponto[1]], s=60, color=AZUL, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(ponto[2], (ponto[0], ponto[1]), xytext=(8, -14), textcoords="offset points",
                    fontsize=8, color=TEXTO)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Taxa de falsa aceitação (FAR)")
    ax.set_ylabel("Taxa de aceitação correta (1 − FRR)")
    ax.set_title(titulo, loc="left")
    _grade_y(ax)
    salvar(fig, caminho)


def distribuicao_classes(classes, contagens, caminho, titulo):
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(classes) + 1.2))
    y = np.arange(len(classes))
    ax.barh(y, contagens, color=AZUL, height=0.55, edgecolor="white", linewidth=2)
    total = sum(contagens)
    for yi, c in zip(y, contagens):
        ax.text(c + total * 0.01, yi, f"{c} ({100 * c / total:.1f}%)", va="center", fontsize=9, color=TEXTO)
    ax.set_yticks(y, classes)
    ax.invert_yaxis()
    ax.set_xlim(0, max(contagens) * 1.28)
    ax.set_xlabel("Quantidade de registros")
    ax.set_title(titulo, loc="left")
    _grade_x(ax)
    salvar(fig, caminho)


def far_frr_por_limiar(limiares, far, frr, caminho, titulo, limiar_atual=None, eer=None):
    """Duas séries no mesmo eixo (mesma unidade: taxa de 0 a 1). Linha azul
    contínua para FAR e laranja tracejada para FRR, com nome escrito na ponta."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(limiares, far, color=AZUL, linewidth=2)
    ax.plot(limiares, frr, color=LARANJA, linewidth=2, linestyle="--")
    ax.text(limiares[-1], far[-1], "  FAR (aceita quem não devia)", color=TEXTO, fontsize=8, va="center")
    ax.text(limiares[0], frr[0], "FRR (barra quem devia entrar)  ", color=TEXTO, fontsize=8, va="center", ha="right")
    if limiar_atual is not None:
        ax.axvline(limiar_atual, color=TEXTO_2, linewidth=1, linestyle=":")
        ax.text(limiar_atual, 1.02, f"limiar atual = {limiar_atual}", color=TEXTO_2, fontsize=8, ha="center")
    if eer is not None:
        ax.scatter([eer[0]], [eer[1]], s=50, color=TEXTO, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"EER ≈ {eer[1]:.2f} (limiar {eer[0]:.1f})", (eer[0], eer[1]), xytext=(8, 8),
                    textcoords="offset points", fontsize=8, color=TEXTO)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Limiar de distância LBPH (aceita se distância ≤ limiar)")
    ax.set_ylabel("Taxa")
    ax.set_title(titulo, loc="left")
    _grade_y(ax)
    salvar(fig, caminho)


def histograma_distancias(genuinas, impostoras, caminho, titulo, limiar_atual=None):
    """Distribuição das distâncias: mesma pessoa (azul) e pessoa diferente (laranja, hachurado)."""
    fig, ax = plt.subplots(figsize=(6.6, 4))
    todos = np.concatenate([genuinas, impostoras])
    bins = np.linspace(todos.min(), todos.max(), 30)
    ax.hist(genuinas, bins=bins, color=AZUL, alpha=0.75, edgecolor="white", linewidth=1)
    ax.hist(impostoras, bins=bins, color=LARANJA, alpha=0.55, edgecolor="white", linewidth=1, hatch="//")
    ax.text(0.02, 0.95, "azul: mesma pessoa", transform=ax.transAxes, color=TEXTO, fontsize=8)
    ax.text(0.02, 0.89, "laranja hachurado: pessoa diferente", transform=ax.transAxes, color=TEXTO, fontsize=8)
    if limiar_atual is not None:
        ax.axvline(limiar_atual, color=TEXTO, linewidth=1, linestyle=":")
        ax.text(limiar_atual, ax.get_ylim()[1] * 0.97, f" limiar {limiar_atual}", color=TEXTO, fontsize=8)
    ax.set_xlabel("Distância média LBPH (menor = mais parecido)")
    ax.set_ylabel("Quantidade de comparações")
    ax.set_title(titulo, loc="left")
    _grade_y(ax)
    salvar(fig, caminho)
