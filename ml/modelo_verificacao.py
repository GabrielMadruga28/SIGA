"""
Modelo supervisionado de VERIFICAÇÃO do SIGA.

A pergunta que o modelo responde: "o usuário mais parecido que o LBPH
encontrou é mesmo a pessoa que está na foto?" (1 = pessoa certa, 0 = não é).
Hoje essa decisão é um limiar fixo (distância <= 58). O modelo tenta decidir
melhor olhando várias características da tentativa ao mesmo tempo.

De onde vêm os dados: da tabela `avaliacoes` do banco do SIGA, preenchida na
tela "Avaliação do reconhecimento". Cada linha é uma tentativa real, feita com
uma pessoa que consentiu, em que o administrador informou quem realmente
estava na foto (a "verdade conhecida"). A foto não é guardada: só os números.

Rodar pelo terminal (na pasta do projeto):  py ml/modelo_verificacao.py
Ou pelo botão "Treinar modelo com os dados atuais" na página Modelo.

Saídas:
  ml/modelos/verificacao.joblib   -> modelo treinado (NÃO vai pro Git)
  ml/resultados/metricas.json     -> só números agregados
  ml/resultados/relatorio.md      -> relatório legível
  ml/resultados/*.png             -> gráficos (sem rostos)
"""
import datetime as dt
import json
import os
import sqlite3
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from ml import graficos  # noqa: E402

PASTA_MODELOS = os.path.join(RAIZ, "ml", "modelos")
PASTA_RESULTADOS = os.path.join(RAIZ, "ml", "resultados")
ARQUIVO_MODELO = "verificacao.joblib"

RANDOM_STATE = 42
LIMIAR_LBPH = 58                 # o mesmo de reconhecimento_facial.LIMIAR_CONFIANCA
MIN_POR_CLASSE_TREINO = 10       # abaixo disso, nem treina
MIN_POR_CLASSE_CONFIAVEL = 30    # abaixo disso, treina mas avisa que o resultado não é conclusivo
CUSTO_FP = 5.0                   # liberar a pessoa errada pesa 5x mais que barrar a pessoa certa
PROPORCAO_TESTE = 0.25

# características usadas pelo modelo (todas numéricas e calculadas na hora da tentativa)
CARACTERISTICAS = [
    "menor_distancia", "segunda_distancia", "margem", "qtd_fotos_candidato", "n_comparados",
    "largura_rosto", "proporcao_rosto", "nitidez", "brilho", "contraste",
]
DESCRICOES = {
    "menor_distancia": "distância LBPH até o usuário mais parecido",
    "segunda_distancia": "distância até o segundo usuário mais parecido",
    "margem": "diferença entre a segunda e a menor distância",
    "qtd_fotos_candidato": "fotos de referência do usuário mais parecido",
    "n_comparados": "usuários com foto comparados",
    "largura_rosto": "largura do rosto detectado (pixels)",
    "proporcao_rosto": "largura do rosto / largura da imagem",
    "nitidez": "nitidez do rosto (variância do Laplaciano)",
    "brilho": "brilho médio do rosto",
    "contraste": "contraste do rosto (desvio padrão)",
}
CLASSES = {1: "Pessoa certa", 0: "Não é a pessoa"}
NOME_BASELINE = "Linha de base (classe mais frequente)"
NOME_LIMIAR = f"Limiar fixo atual (distância ≤ {LIMIAR_LBPH})"


class DadosInsuficientes(Exception):
    pass


# ----------------------------------------------------------------------------
# dados
# ----------------------------------------------------------------------------

def carregar_avaliacoes(db_path):
    if not os.path.exists(db_path):
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM avaliacoes ORDER BY id", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df


def situacao_dados(df):
    """Quantas tentativas existem de cada classe e se já dá para treinar."""
    if df.empty:
        positivos = negativos = 0
    else:
        positivos = int((df["alvo"] == 1).sum())
        negativos = int((df["alvo"] == 0).sum())
    menor = min(positivos, negativos)
    return {
        "total": positivos + negativos,
        "positivos": positivos,
        "negativos": negativos,
        "pode_treinar": menor >= MIN_POR_CLASSE_TREINO,
        "confiavel": menor >= MIN_POR_CLASSE_CONFIAVEL,
        "min_treino": MIN_POR_CLASSE_TREINO,
        "min_confiavel": MIN_POR_CLASSE_CONFIAVEL,
        "faltam_positivos_treino": max(0, MIN_POR_CLASSE_TREINO - positivos),
        "faltam_negativos_treino": max(0, MIN_POR_CLASSE_TREINO - negativos),
        "faltam_positivos_confiavel": max(0, MIN_POR_CLASSE_CONFIAVEL - positivos),
        "faltam_negativos_confiavel": max(0, MIN_POR_CLASSE_CONFIAVEL - negativos),
    }


def matriz_x(df):
    return df.reindex(columns=CARACTERISTICAS).apply(pd.to_numeric, errors="coerce").astype(float)


def decisao_limiar(menor_distancia, limiar=LIMIAR_LBPH):
    return int(menor_distancia is not None and not pd.isna(menor_distancia) and menor_distancia <= limiar)


# ----------------------------------------------------------------------------
# métricas
# ----------------------------------------------------------------------------

def metricas(y_real, y_prev, score=None):
    """Classe positiva = 1 (pessoa certa, ou seja, decisão de LIBERAR).
    Falsa aceitação = liberar quando não era a pessoa (FP)."""
    y_real = np.asarray(y_real).astype(int)
    y_prev = np.asarray(y_prev).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_real, y_prev, labels=[0, 1]).ravel()
    m = {
        "n": int(len(y_real)),
        "acuracia": accuracy_score(y_real, y_prev),
        "precisao": precision_score(y_real, y_prev, zero_division=0),
        "recall": recall_score(y_real, y_prev, zero_division=0),
        "f1": f1_score(y_real, y_prev, zero_division=0),
        "f1_macro": f1_score(y_real, y_prev, average="macro", zero_division=0),
        "vp": int(vp), "fp": int(fp), "fn": int(fn), "vn": int(vn),
        "taxa_falsa_aceitacao": float(fp / (fp + vn)) if (fp + vn) else None,
        "taxa_falsa_rejeicao": float(fn / (fn + vp)) if (fn + vp) else None,
        "matriz_confusao": [[int(vn), int(fp)], [int(fn), int(vp)]],
    }
    if score is not None and len(set(y_real)) == 2:
        score = np.asarray(score, dtype=float)
        score = np.where(np.isnan(score), np.nanmin(score), score)
        m["roc_auc"] = float(roc_auc_score(y_real, score))
    return m


def escolher_limiar(y_real, prob, custo_fp=CUSTO_FP):
    """Limiar de probabilidade que minimiza custo_fp*FP + FN. No empate fica o
    limiar MAIOR (mais exigente para liberar)."""
    y_real = np.asarray(y_real).astype(int)
    melhor = None
    for limiar in np.round(np.linspace(0.05, 0.95, 91), 2):
        prev = prob >= limiar
        fp = int(np.sum((y_real == 0) & prev))
        fn = int(np.sum((y_real == 1) & ~prev))
        custo = custo_fp * fp + fn
        if melhor is None or custo < melhor["custo"] or (custo == melhor["custo"] and limiar > melhor["limiar"]):
            melhor = {"limiar": float(limiar), "custo": float(custo), "fp": fp, "fn": fn}
    melhor["custo_fp"] = custo_fp
    return melhor


def curva_limiar_lbph(df):
    """FAR e FRR do LBPH para vários limiares de distância, com TODAS as
    avaliações (a regra não é treinada, então não há risco de "decorar")."""
    d = pd.to_numeric(df["menor_distancia"], errors="coerce")
    y = df["alvo"].astype(int).values
    validos = d.notna().values
    d, y = d.values[validos], y[validos]
    if len(d) == 0 or len(set(y)) < 2:
        return None
    limiares = np.round(np.arange(np.floor(d.min()) - 1, np.ceil(d.max()) + 2, 0.5), 1)
    far, frr = [], []
    for t in limiares:
        aceita = d <= t
        far.append(float(np.sum(aceita & (y == 0)) / max(1, np.sum(y == 0))))
        frr.append(float(np.sum(~aceita & (y == 1)) / max(1, np.sum(y == 1))))
    far, frr = np.array(far), np.array(frr)
    i = int(np.argmin(np.abs(far - frr)))
    aceita58 = d <= LIMIAR_LBPH
    return {
        "limiares": limiares.tolist(), "far": far.tolist(), "frr": frr.tolist(),
        "eer": {"limiar": float(limiares[i]), "taxa": float((far[i] + frr[i]) / 2)},
        "no_limiar_atual": {
            "far": float(np.sum(aceita58 & (y == 0)) / max(1, np.sum(y == 0))),
            "frr": float(np.sum(~aceita58 & (y == 1)) / max(1, np.sum(y == 1))),
        },
        "distancias_pessoa_certa": d[y == 1].tolist(),
        "distancias_outra_pessoa": d[y == 0].tolist(),
    }


# ----------------------------------------------------------------------------
# treino
# ----------------------------------------------------------------------------

def _modelos():
    imputar = ("imputar", SimpleImputer(strategy="median"))
    escalar = ("escalar", StandardScaler())
    return {
        NOME_BASELINE: (Pipeline([imputar, ("modelo", DummyClassifier(strategy="most_frequent"))]),
                        {"modelo__strategy": ["most_frequent"]}),
        "Regressão Logística": (Pipeline([imputar, escalar, ("modelo", LogisticRegression(
            max_iter=5000, class_weight="balanced"))]), {"modelo__C": [0.1, 1.0, 10.0]}),
        "Árvore de Decisão": (Pipeline([imputar, ("modelo", DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE))]),
            {"modelo__max_depth": [2, 3, 5], "modelo__min_samples_leaf": [1, 3]}),
        "Random Forest": (Pipeline([imputar, ("modelo", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1))]),
            {"modelo__max_depth": [3, None], "modelo__min_samples_leaf": [1, 3]}),
    }


def _contagem_condicoes(df, coluna):
    if coluna not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df[coluna].fillna("não informado").value_counts().items()}


def _erros_por_condicao(df, prev, coluna):
    """Para cada condição (ex.: iluminação fraca), quantas tentativas e quantas
    falsas aceitações/rejeições. Só contagens, sem identificar ninguém."""
    if coluna not in df.columns:
        return []
    tab = pd.DataFrame({"cond": df[coluna].fillna("não informado").values,
                        "y": df["alvo"].astype(int).values, "p": np.asarray(prev).astype(int)})
    saida = []
    for cond, g in tab.groupby("cond"):
        saida.append({
            "condicao": str(cond), "tentativas": int(len(g)),
            "falsas_aceitacoes": int(((g.y == 0) & (g.p == 1)).sum()),
            "falsas_rejeicoes": int(((g.y == 1) & (g.p == 0)).sum()),
        })
    return saida


def treinar(db_path, pasta_modelos=PASTA_MODELOS, pasta_resultados=PASTA_RESULTADOS, custo_fp=CUSTO_FP):
    df = carregar_avaliacoes(db_path)
    sit = situacao_dados(df)
    if not sit["pode_treinar"]:
        raise DadosInsuficientes(
            f"Dados insuficientes para treinar: há {sit['positivos']} tentativas da pessoa certa e "
            f"{sit['negativos']} de outra pessoa. São necessárias pelo menos {MIN_POR_CLASSE_TREINO} de cada."
        )

    X = matriz_x(df)
    y = df["alvo"].astype(int)
    X_tr, X_te, y_tr, y_te, df_tr, df_te = train_test_split(
        X, y, df, test_size=PROPORCAO_TESTE, stratify=y, random_state=RANDOM_STATE)
    k = int(max(2, min(5, y_tr.value_counts().min())))
    folds = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)

    resultados = {}
    melhores = {}
    for nome, (pipe, grade) in _modelos().items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            busca = GridSearchCV(pipe, grade, cv=folds, scoring="f1_macro", n_jobs=1)
            busca.fit(X_tr, y_tr)
        i = busca.best_index_
        modelo = busca.best_estimator_
        prob = modelo.predict_proba(X_te)[:, list(modelo.classes_).index(1)]
        resultados[nome] = {
            "hiperparametros": {p.replace("modelo__", ""): v for p, v in busca.best_params_.items()
                                if p != "modelo__strategy"},
            "cv_f1_macro_media": float(busca.cv_results_["mean_test_score"][i]),
            "cv_f1_macro_desvio": float(busca.cv_results_["std_test_score"][i]),
            "teste": metricas(y_te, modelo.predict(X_te), prob),
        }
        melhores[nome] = modelo

    # regra atual (limiar 58): não aprende nada, então é avaliada nas mesmas dobras e no mesmo teste
    regra = lambda d: np.array([decisao_limiar(v) for v in d["menor_distancia"]])  # noqa: E731
    notas = [f1_score(y_tr.iloc[iv], regra(X_tr.iloc[iv]), average="macro", zero_division=0)
             for _, iv in folds.split(X_tr, y_tr)]
    resultados[NOME_LIMIAR] = {
        "hiperparametros": {"limiar": LIMIAR_LBPH},
        "cv_f1_macro_media": float(np.mean(notas)),
        "cv_f1_macro_desvio": float(np.std(notas)),
        "teste": metricas(y_te, regra(X_te), -X_te["menor_distancia"].fillna(X_te["menor_distancia"].max())),
    }

    concorrentes = ["Regressão Logística", "Árvore de Decisão", "Random Forest"]
    escolhido = max(concorrentes, key=lambda n: resultados[n]["cv_f1_macro_media"])
    modelo_final = melhores[escolhido]

    prob_cv = cross_val_predict(clone(modelo_final), X_tr, y_tr, cv=folds, method="predict_proba")[:, 1]
    limiar = escolher_limiar(y_tr, prob_cv, custo_fp)
    prob_te = modelo_final.predict_proba(X_te)[:, list(modelo_final.classes_).index(1)]
    prev_te = (prob_te >= limiar["limiar"]).astype(int)
    limiar["teste"] = metricas(y_te, prev_te, prob_te)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(modelo_final, X_te, y_te, scoring="f1_macro", n_repeats=30,
                                      random_state=RANDOM_STATE)
    importancias = sorted(
        [{"variavel": c, "descricao": DESCRICOES[c], "media": float(m), "desvio": float(s)}
         for c, m, s in zip(CARACTERISTICAS, perm.importances_mean, perm.importances_std)],
        key=lambda d: d["media"], reverse=True)

    acertos = prev_te == y_te.values
    erros_media = X_te[~acertos].mean().to_dict() if (~acertos).any() else {}
    acertos_media = X_te[acertos].mean().to_dict() if acertos.any() else {}
    curva = curva_limiar_lbph(df)

    descricao_dados = {
        "total_tentativas": sit["total"],
        "tentativas_pessoa_certa": sit["positivos"],
        "tentativas_outra_pessoa": sit["negativos"],
        "tentativas_pessoa_nao_cadastrada": int((df["pessoa_cadastrada"] == 0).sum()) if "pessoa_cadastrada" in df else None,
        "pessoas_cadastradas_avaliadas": int(df["usuario_real_id"].dropna().nunique()) if "usuario_real_id" in df else None,
        "por_iluminacao": _contagem_condicoes(df, "iluminacao"),
        "por_angulo": _contagem_condicoes(df, "angulo"),
        "primeira_data": str(df["data_hora"].iloc[0])[:10] if "data_hora" in df else None,
        "ultima_data": str(df["data_hora"].iloc[-1])[:10] if "data_hora" in df else None,
    }

    os.makedirs(pasta_modelos, exist_ok=True)
    os.makedirs(pasta_resultados, exist_ok=True)

    figuras = {}
    nomes = [NOME_BASELINE, NOME_LIMIAR] + concorrentes
    figuras["comparacao"] = "comparacao_modelos.png"
    graficos.comparacao_modelos(nomes, [resultados[n]["cv_f1_macro_media"] for n in nomes], escolhido,
                                os.path.join(pasta_resultados, figuras["comparacao"]),
                                "F1 macro na validação cruzada (em azul, o escolhido)",
                                rotulo_x="F1 macro (média da validação cruzada no treino)")
    figuras["matriz"] = "matriz_confusao.png"
    graficos.matriz_confusao(limiar["teste"]["matriz_confusao"], [CLASSES[0], CLASSES[1]],
                             os.path.join(pasta_resultados, figuras["matriz"]),
                             f"Matriz de confusão no teste: {escolhido}")
    figuras["importancia"] = "importancia_variaveis.png"
    graficos.importancia([d["variavel"] for d in importancias], [d["media"] for d in importancias],
                         [d["desvio"] for d in importancias], os.path.join(pasta_resultados, figuras["importancia"]),
                         "Importância por permutação (teste)")
    if len(set(y_te)) == 2:
        fpr, tpr, _ = roc_curve(y_te, prob_te)
        t = limiar["teste"]
        figuras["roc"] = "curva_roc.png"
        graficos.curva_roc(fpr, tpr, resultados[escolhido]["teste"].get("roc_auc", float("nan")),
                           os.path.join(pasta_resultados, figuras["roc"]), f"Curva ROC no teste: {escolhido}",
                           ponto=(t["taxa_falsa_aceitacao"] or 0, 1 - (t["taxa_falsa_rejeicao"] or 0),
                                  f"limiar {limiar['limiar']:.2f}"))
    if curva:
        figuras["far_frr"] = "far_frr_lbph.png"
        graficos.far_frr_por_limiar(curva["limiares"], curva["far"], curva["frr"],
                                    os.path.join(pasta_resultados, figuras["far_frr"]),
                                    "LBPH: falsa aceitação e falsa rejeição por limiar",
                                    limiar_atual=LIMIAR_LBPH, eer=(curva["eer"]["limiar"], curva["eer"]["taxa"]))
        figuras["distancias"] = "distribuicao_distancias.png"
        graficos.histograma_distancias(np.array(curva["distancias_pessoa_certa"]),
                                       np.array(curva["distancias_outra_pessoa"]),
                                       os.path.join(pasta_resultados, figuras["distancias"]),
                                       "Menor distância LBPH por tipo de tentativa", limiar_atual=LIMIAR_LBPH)

    referencia = X_tr.median().to_dict()
    pacote = {
        "pipeline": modelo_final,
        "modelo_nome": escolhido,
        "caracteristicas": CARACTERISTICAS,
        "limiar": limiar["limiar"],
        "referencia": referencia,
        "confiavel": sit["confiavel"],
        "n_treino": int(len(X_tr)),
        "n_total": sit["total"],
        "versao_sklearn": sklearn.__version__,
        "treinado_em": dt.datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(pacote, os.path.join(pasta_modelos, ARQUIVO_MODELO))

    regra_tudo = np.array([decisao_limiar(v) for v in df["menor_distancia"]])
    resumo = {
        "gerado_em": pacote["treinado_em"],
        "versao_sklearn": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "situacao": sit,
        "aviso_confiabilidade": None if sit["confiavel"] else (
            f"Poucos dados: menos de {MIN_POR_CLASSE_CONFIAVEL} tentativas em pelo menos uma das classes. "
            "Os números abaixo são preliminares e NÃO são conclusivos."),
        "dados": descricao_dados,
        "divisao": {"treino": int(len(X_tr)), "teste": int(len(X_te)), "dobras_cv": k,
                    "proporcao_teste": PROPORCAO_TESTE},
        "modelos": resultados,
        "modelo_escolhido": escolhido,
        "criterio_escolha": "maior F1 macro médio na validação cruzada do treino (o teste não participa da escolha)",
        "limiar_probabilidade": limiar,
        "importancia_permutacao": importancias,
        "erros_teste": {
            "total": int((~acertos).sum()), "de": int(len(acertos)),
            "media_caracteristicas_nos_erros": erros_media,
            "media_caracteristicas_nos_acertos": acertos_media,
        },
        "erros_limiar58_por_iluminacao": _erros_por_condicao(df, regra_tudo, "iluminacao"),
        "erros_limiar58_por_angulo": _erros_por_condicao(df, regra_tudo, "angulo"),
        "lbph_por_limiar": None if not curva else {
            "eer": curva["eer"], "no_limiar_atual": curva["no_limiar_atual"],
            "n_pessoa_certa": len(curva["distancias_pessoa_certa"]),
            "n_outra_pessoa": len(curva["distancias_outra_pessoa"]),
            "faixa_pessoa_certa": [float(np.min(curva["distancias_pessoa_certa"])),
                                   float(np.max(curva["distancias_pessoa_certa"]))] if curva["distancias_pessoa_certa"] else None,
            "faixa_outra_pessoa": [float(np.min(curva["distancias_outra_pessoa"])),
                                   float(np.max(curva["distancias_outra_pessoa"]))] if curva["distancias_outra_pessoa"] else None,
        },
        "figuras": figuras,
    }
    resumo = _json(resumo)
    with open(os.path.join(pasta_resultados, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    escrever_relatorio(resumo, os.path.join(pasta_resultados, "relatorio.md"))
    _cache_modelo.clear()
    return resumo


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 6)
    return obj


# ----------------------------------------------------------------------------
# relatório
# ----------------------------------------------------------------------------

def _p(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def _n(v):
    return "-" if v is None else f"{v:.3f}"


def escrever_relatorio(r, caminho):
    d = r["dados"]
    L = ["# SIGA: relatório do modelo de verificação", "",
         "Dados coletados pelo próprio SIGA na tela Avaliação do reconhecimento, com pessoas que consentiram. "
         "Nenhuma imagem é guardada e nenhuma pessoa é identificada neste relatório.", ""]
    if r["aviso_confiabilidade"]:
        L += [f"> **ATENÇÃO:** {r['aviso_confiabilidade']}", ""]
    L += [f"Gerado em {r['gerado_em']} (scikit-learn {r['versao_sklearn']}, random_state={r['random_state']}).", "",
          "## Dados", "",
          f"{d['total_tentativas']} tentativas avaliadas entre {d['primeira_data']} e {d['ultima_data']}: "
          f"{d['tentativas_pessoa_certa']} em que o usuário mais parecido era a pessoa certa e "
          f"{d['tentativas_outra_pessoa']} em que não era (destas, {d['tentativas_pessoa_nao_cadastrada']} com "
          f"pessoa não cadastrada). Pessoas cadastradas avaliadas: {d['pessoas_cadastradas_avaliadas']}.", "",
          "Iluminação: " + (", ".join(f"{k} = {v}" for k, v in d["por_iluminacao"].items()) or "-") + ". "
          "Ângulo: " + (", ".join(f"{k} = {v}" for k, v in d["por_angulo"].items()) or "-") + ".", "",
          f"Divisão estratificada: treino {r['divisao']['treino']}, teste {r['divisao']['teste']}; "
          f"validação cruzada com {r['divisao']['dobras_cv']} dobras no treino.", "",
          "## Comparação", "",
          "| Método | CV F1 macro (média ± desvio) | Teste F1 macro | Teste falsa aceitação | Teste falsa rejeição | Teste AUC |",
          "|---|---|---|---|---|---|"]
    for nome, m in r["modelos"].items():
        t = m["teste"]
        marca = " **(escolhido)**" if nome == r["modelo_escolhido"] else ""
        L.append(f"| {nome}{marca} | {_n(m['cv_f1_macro_media'])} ± {_n(m['cv_f1_macro_desvio'])} | "
                 f"{_n(t['f1_macro'])} | {_p(t['taxa_falsa_aceitacao'])} | {_p(t['taxa_falsa_rejeicao'])} | "
                 f"{_n(t.get('roc_auc'))} |")
    lp = r["limiar_probabilidade"]
    t = lp["teste"]
    L += ["", f"Critério de escolha: {r['criterio_escolha']}.", "",
          f"## Modelo escolhido: {r['modelo_escolhido']}", "",
          f"Limiar de probabilidade escolhido por validação cruzada no treino, minimizando "
          f"{lp['custo_fp']:g} × falsas aceitações + 1 × falsas rejeições: **{lp['limiar']:.2f}**.", "",
          f"No teste ({t['n']} tentativas): acurácia {_p(t['acuracia'])}, precisão {_n(t['precisao'])}, "
          f"recall {_n(t['recall'])}, F1 {_n(t['f1'])}, F1 macro {_n(t['f1_macro'])}, falsa aceitação "
          f"{_p(t['taxa_falsa_aceitacao'])} ({t['fp']} casos), falsa rejeição {_p(t['taxa_falsa_rejeicao'])} "
          f"({t['fn']} casos).", "",
          "Matriz de confusão (linhas = real, colunas = previsto; ordem: não é a pessoa, pessoa certa): "
          f"{t['matriz_confusao']}.", "",
          "## Importância das características (permutação no teste)", ""]
    for i in r["importancia_permutacao"]:
        L.append(f"- {i['descricao']} (`{i['variavel']}`): {i['media']:.4f} ± {i['desvio']:.4f}")
    lb = r.get("lbph_por_limiar")
    if lb:
        L += ["", "## LBPH por limiar (todas as tentativas)", "",
              f"Com o limiar atual de {LIMIAR_LBPH}: falsa aceitação {_p(lb['no_limiar_atual']['far'])}, falsa "
              f"rejeição {_p(lb['no_limiar_atual']['frr'])}. Taxa de erro igual (EER) ≈ {_p(lb['eer']['taxa'])} "
              f"no limiar {lb['eer']['limiar']}. Faixa da menor distância: pessoa certa "
              f"{lb['faixa_pessoa_certa']}, outra pessoa {lb['faixa_outra_pessoa']}."]
    L += ["", "## Erros do limiar 58 por condição", ""]
    for chave, rot in (("erros_limiar58_por_iluminacao", "Iluminação"), ("erros_limiar58_por_angulo", "Ângulo")):
        for e in r[chave]:
            L.append(f"- {rot} {e['condicao']}: {e['tentativas']} tentativas, {e['falsas_aceitacoes']} falsas "
                     f"aceitações, {e['falsas_rejeicoes']} falsas rejeições")
    L += ["", "## Gráficos", ""] + [f"![{k}]({v})" for k, v in r["figuras"].items()]
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# uso do modelo (API e decisão de acesso)
# ----------------------------------------------------------------------------

_cache_modelo = {}


def carregar_modelo(pasta_modelos=PASTA_MODELOS):
    caminho = os.path.join(pasta_modelos, ARQUIVO_MODELO)
    if not os.path.exists(caminho):
        return None
    chave = (caminho, os.path.getmtime(caminho))
    if chave not in _cache_modelo:
        _cache_modelo.clear()
        try:
            _cache_modelo[chave] = joblib.load(caminho)
        except Exception:
            return None
    return _cache_modelo[chave]


def carregar_metricas(pasta_resultados=PASTA_RESULTADOS):
    caminho = os.path.join(pasta_resultados, "metricas.json")
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def prever(pacote, caracteristicas):
    """Probabilidade de ser a pessoa certa + decisão + o que mais pesou.

    "O que mais pesou": para cada característica, trocamos o valor da
    tentativa pelo valor típico (mediana do treino) e vemos quanto a
    probabilidade muda. Quanto maior a mudança, mais aquela característica
    influenciou esta decisão específica."""
    linha = pd.DataFrame([{c: caracteristicas.get(c) for c in pacote["caracteristicas"]}]).apply(
        pd.to_numeric, errors="coerce").astype(float)
    modelo = pacote["pipeline"]
    idx = list(modelo.classes_).index(1)
    prob = float(modelo.predict_proba(linha)[0, idx])
    pesos = []
    for c in pacote["caracteristicas"]:
        if pd.isna(linha.at[0, c]):
            continue
        alterada = linha.copy()
        alterada.at[0, c] = pacote["referencia"].get(c, np.nan)
        delta = prob - float(modelo.predict_proba(alterada)[0, idx])
        pesos.append({"variavel": c, "descricao": DESCRICOES.get(c, c), "valor": float(linha.at[0, c]),
                      "efeito": round(delta, 4),
                      "sentido": "aumentou" if delta > 0 else ("diminuiu" if delta < 0 else "não mudou")})
    pesos.sort(key=lambda p: abs(p["efeito"]), reverse=True)
    return {
        "probabilidade_pessoa_certa": round(prob, 4),
        "limiar": pacote["limiar"],
        "decisao": "liberar" if prob >= pacote["limiar"] else "bloquear",
        "principais_variaveis": pesos[:5],
        "modelo": pacote["modelo_nome"],
        "treinado_em": pacote["treinado_em"],
        "confiavel": pacote["confiavel"],
    }


if __name__ == "__main__":
    banco = os.environ.get("SIGA_DB_PATH") or os.path.join(os.environ.get("SIGA_DADOS_DIR") or RAIZ, "catraca.db")
    try:
        r = treinar(banco)
    except DadosInsuficientes as erro:
        print(erro)
        sys.exit(1)
    print(f"Modelo escolhido: {r['modelo_escolhido']} | limiar {r['limiar_probabilidade']['limiar']:.2f}")
    if r["aviso_confiabilidade"]:
        print("ATENÇÃO:", r["aviso_confiabilidade"])
    print("Relatório: ml/resultados/relatorio.md")
