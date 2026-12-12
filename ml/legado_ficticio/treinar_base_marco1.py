"""
LEGADO / EXEMPLO DO MARCO 1. FORA DO FLUXO PRINCIPAL DO SIGA.

Este script treina modelos com a base FICTÍCIA em Excel do Marco 1. Ele foi
mantido só como registro histórico do exercício de modelagem daquela etapa.
O SIGA NÃO usa este modelo, e nenhuma métrica gerada aqui deve ser citada
como resultado do sistema. O modelo real do SIGA é treinado com as
avaliações coletadas no próprio sistema (ver ml/modelo_verificacao.py).

Saídas: ml/legado_ficticio/modelos/ e ml/legado_ficticio/resultados/.

IMPORTANTE: os dados usados aqui são FICTÍCIOS. Eles vêm da base criada pelos
autores no Marco 1 (planilha Excel com Pessoas, Salas, Câmeras,
Eventos_Reconhecimento, Rastreamento_Corporal, Presença_Sala e Alertas).
Nenhum dado de pessoa real é usado no treino.

Tarefas (as mesmas da linha de base do Marco 1):
  1) evento_facial: prever se um evento de reconhecimento facial é
     "autorizado" ou "não autorizado / não reconhecido" (classificação binária);
  2) tipo_alerta: prever o tipo de um alerta (classificação multiclasse).

Como usar (no terminal, dentro da pasta do projeto):
  py ml/treinar_modelo.py --listar          -> mostra as abas e colunas da planilha
  py ml/treinar_modelo.py                   -> treina as duas tarefas
  py ml/treinar_modelo.py --tarefa tipo_alerta
  py ml/treinar_modelo.py --alvo evento_facial=resultado --remover evento_facial=confianca

O que o script faz, em ordem:
  1. lê a planilha de dados/ e acha a aba de cada tarefa;
  2. junta as tabelas de apoio (Pessoas, Salas, Câmeras) pelas colunas de id;
  3. prepara as variáveis: tira identificadores (nome, CPF, ids únicos),
     transforma data/hora em hora do dia e dia da semana;
  4. divide em treino (60%), validação (20%) e teste (20%), estratificado,
     com random_state fixo (42) para o resultado ser reproduzível;
  5. treina a linha de base (DummyClassifier, classe mais frequente) e três
     modelos (Regressão Logística, Árvore de Decisão e Random Forest), cada um
     com uma busca pequena de hiperparâmetros por validação cruzada;
  6. escolhe o melhor pelo F1 macro na VALIDAÇÃO (o teste não participa da
     escolha) e mede todos uma única vez no TESTE;
  7. na tarefa binária, escolhe o limiar de decisão que minimiza um custo em
     que liberar quem não deve (falso positivo) pesa mais que barrar quem
     deveria entrar (falso negativo);
  8. calcula a importância das variáveis por permutação e lista os erros;
  9. salva o modelo em ml/modelos/ e as métricas, gráficos e o relatório em
     ml/resultados/.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import unicodedata
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PASTA_LEGADO = os.path.dirname(os.path.abspath(__file__))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from ml import graficos  # noqa: E402

RANDOM_STATE = 42
MIN_POR_CLASSE = 5          # classes com menos exemplos viram "Outros"
CUSTO_FP_PADRAO = 5.0       # peso de liberar quem não deve, em relação a barrar quem deveria entrar
AVISO_DADOS = (
    "Dados FICTÍCIOS: base criada pelos autores no Marco 1, sem nenhuma pessoa real. "
    "Os números servem para avaliar o método, não o desempenho em uma empresa de verdade."
)

PASTA_DADOS = os.path.join(RAIZ, "dados")
PASTA_MODELOS = os.path.join(PASTA_LEGADO, "modelos")
PASTA_RESULTADOS = os.path.join(PASTA_LEGADO, "resultados")

TAREFAS = {
    "evento_facial": {
        "titulo": "Evento facial: autorizado ou não autorizado/não reconhecido",
        "abas": ["eventos_reconhecimento", "eventos_de_reconhecimento", "eventos"],
        "alvo_palavras": ["resultado", "status", "situacao", "classe", "decisao", "autoriz", "reconhec"],
        "binaria": True,
    },
    "tipo_alerta": {
        "titulo": "Tipo de alerta",
        "abas": ["alertas", "alerta"],
        "alvo_palavras": ["tipo_alerta", "tipo", "categoria", "classe", "motivo"],
        "binaria": False,
    },
}

# tabelas de apoio que podem ser juntadas às tabelas das tarefas
DIMENSOES = ["pessoas", "salas", "cameras"]

# colunas que identificam diretamente uma pessoa ou são texto livre: saem sempre
PADRAO_IDENTIFICADOR = re.compile(
    r"(^|_)(nome|cpf|rg|email|e_mail|telefone|celular|matricula|endereco|foto|imagem|"
    r"observacao|observacoes|obs|descricao|comentario)(_|$)"
)
PADRAO_ID = re.compile(r"(^id$|^id_|_id$|^cod_|^codigo)")
DIAS_SEMANA = ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"]


# ----------------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------------

def normalizar(texto):
    """'Presença_Sala' -> 'presenca_sala'; 'Tipo de Alerta' -> 'tipo_de_alerta'."""
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    texto = re.sub(r"[^0-9a-zA-Z]+", "_", texto.strip().lower())
    return texto.strip("_")


def _json(obj):
    """Converte tipos do numpy/pandas para tipos que o json aceita."""
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else round(float(obj), 6)
    if isinstance(obj, float):
        return None if np.isnan(obj) else round(obj, 6)
    if isinstance(obj, np.ndarray):
        return _json(obj.tolist())
    if isinstance(obj, (pd.Timestamp, dt.datetime, dt.date)):
        return obj.isoformat()
    return obj


def achar_planilha(caminho=None):
    if caminho:
        if not os.path.exists(caminho):
            raise SystemExit(f"Planilha não encontrada: {caminho}")
        return caminho
    candidatos = sorted(glob.glob(os.path.join(PASTA_DADOS, "*.xlsx")) + glob.glob(os.path.join(PASTA_DADOS, "*.xls")))
    candidatos = [c for c in candidatos if not os.path.basename(c).startswith("~$")]
    if not candidatos:
        raise SystemExit(
            "Nenhuma planilha encontrada em dados/. Coloque o Excel do Marco 1 nessa pasta "
            "ou informe o caminho com --excel."
        )
    return candidatos[0]


def ler_planilha(caminho):
    """Lê todas as abas e padroniza os nomes de abas e colunas."""
    brutas = pd.read_excel(caminho, sheet_name=None)
    abas = {}
    for nome, df in brutas.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        df.columns = [normalizar(c) for c in df.columns]
        df = df.loc[:, [c for c in df.columns if c and not c.startswith("unnamed")]]
        abas[normalizar(nome)] = df
    return abas


def achar_aba(abas, candidatos):
    for cand in candidatos:
        if cand in abas:
            return cand
    for cand in candidatos:
        for nome in abas:
            if cand in nome and "dicionario" not in nome:
                return nome
    return None


def achar_alvo(df, palavras, forcado=None):
    if forcado:
        forcado = normalizar(forcado)
        if forcado not in df.columns:
            raise SystemExit(f"A coluna-alvo '{forcado}' não existe. Colunas: {list(df.columns)}")
        return forcado
    for palavra in palavras:
        for col in df.columns:
            if palavra in col and not PADRAO_ID.search(col):
                n = df[col].nunique(dropna=True)
                if 2 <= n <= 20:
                    return col
    return None


# ----------------------------------------------------------------------------
# preparação dos dados
# ----------------------------------------------------------------------------

def _chave_dimensao(df):
    """Primeira coluna com cara de id e valores únicos (a chave da tabela)."""
    for col in df.columns:
        if PADRAO_ID.search(col) and df[col].notna().all() and df[col].is_unique:
            return col
    return None


def _tokens(nome):
    return set(t for t in nome.split("_") if t)


def juntar_dimensoes(fato, abas, nome_fato):
    """Junta Pessoas, Salas e Câmeras à tabela da tarefa quando há uma coluna
    de id em comum (ex.: id_camera). Repete para permitir junção encadeada
    (evento -> câmera -> sala)."""
    juntadas = []
    for _ in range(3):
        mudou = False
        for dim in DIMENSOES:
            nome_dim = achar_aba(abas, [dim])
            if nome_dim is None or nome_dim == nome_fato or nome_dim in juntadas:
                continue
            tabela = abas[nome_dim]
            chave = _chave_dimensao(tabela)
            if chave is None:
                continue
            col_fato = chave if chave in fato.columns else None
            if col_fato is None:
                for col in fato.columns:
                    if PADRAO_ID.search(col) and _tokens(col) == _tokens(chave):
                        col_fato = col
                        break
            if col_fato is None:
                continue
            prefixo = dim.rstrip("s")
            renomear = {}
            for col in tabela.columns:
                if col == chave:
                    continue
                novo = col if col.startswith(prefixo) else f"{prefixo}_{col}"
                if novo in fato.columns:
                    novo = f"{novo}_{nome_dim}"
                renomear[col] = novo
            apoio = tabela.rename(columns=renomear)
            fato = fato.merge(apoio, how="left", left_on=col_fato, right_on=chave, suffixes=("", "_dup"))
            if chave != col_fato and chave in fato.columns:
                fato = fato.drop(columns=[chave])
            juntadas.append(nome_dim)
            mudou = True
        if not mudou:
            break
    return fato, juntadas


def _eh_hora_texto(serie):
    amostra = serie.dropna().astype(str).head(50)
    return len(amostra) > 0 and amostra.str.match(r"^\d{1,2}:\d{2}(:\d{2})?$").mean() > 0.9


def _hora_decimal_de_texto(serie):
    partes = serie.astype(str).str.extract(r"^(\d{1,2}):(\d{2})")
    return pd.to_numeric(partes[0], errors="coerce") + pd.to_numeric(partes[1], errors="coerce") / 60


def preparar_variaveis(df, alvo, remover_extra=()):
    """Devolve (X, info). X só tem variáveis que fazem sentido para o modelo."""
    X = df.drop(columns=[alvo]).copy()
    info = {"removidas": [], "derivadas": []}

    def remover(col, motivo):
        if col in X.columns:
            del X[col]
            info["removidas"].append({"coluna": col, "motivo": motivo})

    for col in list(X.columns):
        if normalizar(col) in {normalizar(r) for r in remover_extra}:
            remover(col, "removida a pedido (--remover)")

    for col in list(X.columns):
        if PADRAO_IDENTIFICADOR.search(col):
            remover(col, "identifica a pessoa ou é texto livre")

    # datas e horas
    for col in list(X.columns):
        serie = X[col]
        amostra = serie.dropna()
        if amostra.empty:
            continue
        if amostra.map(lambda v: isinstance(v, dt.time)).mean() > 0.9:
            X[f"{col}_hora"] = serie.map(lambda v: v.hour + v.minute / 60 if isinstance(v, dt.time) else np.nan)
            info["derivadas"].append(f"{col} -> {col}_hora")
            remover(col, "convertida em hora do dia")
            continue
        if serie.dtype == object and _eh_hora_texto(serie):
            X[f"{col}_hora"] = _hora_decimal_de_texto(serie)
            info["derivadas"].append(f"{col} -> {col}_hora")
            remover(col, "convertida em hora do dia")
            continue
        convertida = None
        if pd.api.types.is_datetime64_any_dtype(serie):
            convertida = serie
        elif serie.dtype == object and re.search(r"(data|hora|date|time|timestamp|instante|momento)", col):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tentativa = pd.to_datetime(serie, errors="coerce", dayfirst=True)
            if tentativa.notna().mean() > 0.9:
                convertida = tentativa
        if convertida is not None:
            tem_hora = ((convertida.dt.hour + convertida.dt.minute) > 0).mean() > 0.05
            if tem_hora:
                X[f"{col}_hora"] = convertida.dt.hour + convertida.dt.minute / 60
                info["derivadas"].append(f"{col} -> {col}_hora")
            if convertida.dt.normalize().nunique() > 1:
                X[f"{col}_dia_semana"] = convertida.dt.dayofweek.map(
                    lambda d: DIAS_SEMANA[int(d)] if pd.notna(d) else np.nan)
                X[f"{col}_fim_de_semana"] = (convertida.dt.dayofweek >= 5).astype(float)
                info["derivadas"].append(f"{col} -> {col}_dia_semana, {col}_fim_de_semana")
            remover(col, "data/hora convertida em variáveis derivadas")

    n = len(X)
    for col in list(X.columns):
        serie = X[col]
        unicos = serie.nunique(dropna=True)
        if unicos <= 1:
            remover(col, "valor constante")
        elif PADRAO_ID.search(col) and unicos > 15:
            remover(col, f"identificador com muitos valores ({unicos})")
        elif serie.dtype == object and unicos == n:
            remover(col, "um valor diferente por linha (identificador)")
        elif serie.dtype == object and unicos > max(30, 0.5 * n):
            remover(col, f"texto com valores demais ({unicos})")

    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(float)
        elif not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
        elif PADRAO_ID.search(col):
            # id numérico com poucos valores (ex.: id da sala) é categoria, não quantidade
            X[col] = X[col].map(lambda v: str(int(v)) if pd.notna(v) else np.nan).astype(object)

    return X, info


def tipos_colunas(X):
    numericas = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categoricas = [c for c in X.columns if c not in numericas]
    return numericas, categoricas


def montar_preprocessador(numericas, categoricas):
    return ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())]), numericas),
        ("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categoricas),
    ])


def modelos_candidatos():
    """Nome -> (estimador, grade de hiperparâmetros)."""
    return {
        "Linha de base (classe mais frequente)": (DummyClassifier(strategy="most_frequent"), {}),
        "Regressão Logística": (
            LogisticRegression(max_iter=5000, class_weight="balanced"),
            {"modelo__C": [0.1, 1.0, 10.0]},
        ),
        "Árvore de Decisão": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"modelo__max_depth": [3, 5, None], "modelo__min_samples_leaf": [1, 5]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"modelo__max_depth": [None, 8], "modelo__min_samples_leaf": [1, 3]},
        ),
    }


NOME_BASELINE = "Linha de base (classe mais frequente)"


# ----------------------------------------------------------------------------
# métricas
# ----------------------------------------------------------------------------

def calcular_metricas(y_real, y_prev, classes, positiva=None, prob_positiva=None):
    m = {
        "n": int(len(y_real)),
        "acuracia": accuracy_score(y_real, y_prev),
        "acuracia_balanceada": balanced_accuracy_score(y_real, y_prev),
        "precisao_macro": precision_score(y_real, y_prev, average="macro", zero_division=0),
        "recall_macro": recall_score(y_real, y_prev, average="macro", zero_division=0),
        "f1_macro": f1_score(y_real, y_prev, average="macro", zero_division=0),
        "matriz_confusao": confusion_matrix(y_real, y_prev, labels=classes).tolist(),
        "classes": list(classes),
        "por_classe": {},
    }
    rel = classification_report(y_real, y_prev, labels=classes, output_dict=True, zero_division=0)
    for c in classes:
        r = rel.get(str(c), {})
        m["por_classe"][str(c)] = {
            "precisao": r.get("precision", 0.0), "recall": r.get("recall", 0.0),
            "f1": r.get("f1-score", 0.0), "suporte": int(r.get("support", 0)),
        }
    if positiva is not None:
        real_pos = np.asarray(y_real) == positiva
        prev_pos = np.asarray(y_prev) == positiva
        vp = int(np.sum(real_pos & prev_pos))
        fp = int(np.sum(~real_pos & prev_pos))
        fn = int(np.sum(real_pos & ~prev_pos))
        vn = int(np.sum(~real_pos & ~prev_pos))
        m["vp"], m["fp"], m["fn"], m["vn"] = vp, fp, fn, vn
        m["taxa_falsa_aceitacao"] = fp / (fp + vn) if (fp + vn) else 0.0
        m["taxa_falsa_rejeicao"] = fn / (fn + vp) if (fn + vp) else 0.0
        if prob_positiva is not None and len(set(real_pos)) == 2:
            m["roc_auc"] = roc_auc_score(real_pos, prob_positiva)
    return m


def escolher_limiar(y_real, prob_positiva, positiva, custo_fp):
    """Limiar que minimiza custo = custo_fp * FP + 1 * FN (desempate: limiar maior,
    que é o lado mais conservador para liberar acesso)."""
    real_pos = np.asarray(y_real) == positiva
    melhor = None
    for limiar in np.round(np.linspace(0.05, 0.95, 91), 2):
        prev_pos = prob_positiva >= limiar
        fp = np.sum(~real_pos & prev_pos)
        fn = np.sum(real_pos & ~prev_pos)
        custo = custo_fp * fp + fn
        if melhor is None or custo < melhor[1] or (custo == melhor[1] and limiar > melhor[0]):
            melhor = (float(limiar), float(custo), int(fp), int(fn))
    return {"limiar": melhor[0], "custo": melhor[1], "fp": melhor[2], "fn": melhor[3], "custo_fp": custo_fp}


def mapa_variaveis_originais(preprocessador, numericas, categoricas):
    """Para cada coluna gerada pelo pré-processamento (one-hot), diz de qual
    variável original ela veio. Usado para somar importâncias por variável."""
    origem = list(numericas)
    if categoricas:
        onehot = preprocessador.named_transformers_["cat"].named_steps["onehot"]
        for col, cats in zip(categoricas, onehot.categories_):
            origem.extend([col] * len(cats))
    return origem


def importancia_nativa(pipeline, numericas, categoricas):
    modelo = pipeline.named_steps["modelo"]
    origem = mapa_variaveis_originais(pipeline.named_steps["prep"], numericas, categoricas)
    if hasattr(modelo, "feature_importances_"):
        valores = modelo.feature_importances_
        tipo = "importância de Gini da árvore/floresta"
    elif hasattr(modelo, "coef_"):
        valores = np.abs(modelo.coef_).mean(axis=0)
        tipo = "média do |coeficiente| da Regressão Logística (variáveis padronizadas)"
    else:
        return None
    soma = {}
    for nome, v in zip(origem, valores):
        soma[nome] = soma.get(nome, 0.0) + float(v)
    ordenado = sorted(soma.items(), key=lambda kv: kv[1], reverse=True)
    return {"tipo": tipo, "valores": [{"variavel": k, "valor": v} for k, v in ordenado]}


def checar_vazamento(X, y, folds):
    """Variáveis que sozinhas acertam quase tudo podem ser 'vazamento' (informação
    que só existe depois do resultado). O script não remove, só avisa."""
    suspeitas = []
    for col in X.columns:
        numericas, categoricas = tipos_colunas(X[[col]])
        pipe = Pipeline([
            ("prep", montar_preprocessador(numericas, categoricas)),
            ("modelo", DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)),
        ])
        try:
            nota = cross_val_score(pipe, X[[col]], y, cv=folds, scoring="balanced_accuracy").mean()
        except ValueError:
            continue
        if nota >= 0.98:
            suspeitas.append({"coluna": col, "acuracia_balanceada_sozinha": float(nota)})
    return suspeitas


# ----------------------------------------------------------------------------
# treino de uma tarefa
# ----------------------------------------------------------------------------

def preparar_alvo(serie, binaria):
    y = serie.map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    info = {"original": y.value_counts().to_dict()}
    positiva = None
    if binaria:
        def eh_autorizado(v):
            n = normalizar(v)
            return any(p in n for p in ("autoriz", "liberad", "permitid", "reconhecid", "aprovad")) and not re.search(
                r"(^|_)(nao|negad|nega|sem|des)", n)
        valores = sorted(y.dropna().unique())
        positivos = [v for v in valores if eh_autorizado(v)]
        if len(valores) == 2 and len(positivos) == 1:
            positiva = positivos[0]
        elif positivos:
            y = y.map(lambda v: "Autorizado" if (pd.notna(v) and eh_autorizado(v)) else (
                "Não autorizado" if pd.notna(v) else np.nan))
            positiva = "Autorizado"
            info["binarizacao"] = (
                f"Valores {positivos} viraram 'Autorizado' e os demais viraram 'Não autorizado'."
            )
        else:
            info["aviso_positiva"] = "Não foi possível identificar a classe 'autorizado'; métricas de FAR/FRR omitidas."
    else:
        contagem = y.value_counts()
        raras = contagem[contagem < MIN_POR_CLASSE].index.tolist()
        if raras:
            y = y.map(lambda v: "Outros" if v in raras else v)
            info["agrupadas_em_outros"] = raras
    return y, positiva, info


def treinar_tarefa(chave, cfg, abas, args):
    print(f"\n=== Tarefa: {cfg['titulo']} ===")
    nome_aba = achar_aba(abas, cfg["abas"])
    if nome_aba is None:
        print(f"  Aba não encontrada (procurei {cfg['abas']}). Tarefa pulada.")
        return None
    df = abas[nome_aba].copy()
    alvo = achar_alvo(df, cfg["alvo_palavras"], args.alvo.get(chave))
    if alvo is None:
        print(f"  Não achei a coluna-alvo na aba '{nome_aba}'. Use --alvo {chave}=<coluna>. "
              f"Colunas: {list(df.columns)}")
        return None
    print(f"  Aba: {nome_aba} ({len(df)} linhas) | alvo: {alvo}")

    df, juntadas = juntar_dimensoes(df, abas, nome_aba)
    if juntadas:
        print(f"  Tabelas de apoio juntadas: {', '.join(juntadas)}")

    y, positiva, info_alvo = preparar_alvo(df[alvo], cfg["binaria"])
    validas = y.notna()
    df, y = df.loc[validas].reset_index(drop=True), y.loc[validas].reset_index(drop=True)
    X, info_var = preparar_variaveis(df, alvo, args.remover.get(chave, []))
    classes = sorted(y.unique())
    if len(classes) < 2 or X.shape[1] == 0:
        print("  Dados insuficientes (menos de 2 classes ou nenhuma variável). Tarefa pulada.")
        return None
    numericas, categoricas = tipos_colunas(X)
    print(f"  {len(X)} linhas, {X.shape[1]} variáveis ({len(numericas)} numéricas, {len(categoricas)} categóricas)")
    print(f"  Classes: {y.value_counts().to_dict()}")

    # divisão 60/20/20 estratificada
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=RANDOM_STATE)
    k = int(max(2, min(5, y_tr.value_counts().min())))
    folds = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
    print(f"  Divisão: treino {len(X_tr)}, validação {len(X_va)}, teste {len(X_te)} | validação cruzada com {k} dobras")

    suspeitas = checar_vazamento(X_tr, y_tr, folds)
    for s in suspeitas:
        print(f"  ATENÇÃO: '{s['coluna']}' sozinha acerta {s['acuracia_balanceada_sozinha']:.0%} (possível vazamento)")

    resultados = {}
    melhores = {}
    for nome, (estimador, grade) in modelos_candidatos().items():
        pipe = Pipeline([("prep", montar_preprocessador(numericas, categoricas)), ("modelo", estimador)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            busca = GridSearchCV(pipe, grade or {"modelo__strategy": ["most_frequent"]},
                                 cv=folds, scoring="f1_macro", n_jobs=-1)
            busca.fit(X_tr, y_tr)
        i = busca.best_index_
        prev_va = busca.best_estimator_.predict(X_va)
        resultados[nome] = {
            "melhores_hiperparametros": {k.replace("modelo__", ""): v for k, v in busca.best_params_.items()
                                         if k != "modelo__strategy"},
            "cv_f1_macro_media": busca.cv_results_["mean_test_score"][i],
            "cv_f1_macro_desvio": busca.cv_results_["std_test_score"][i],
            "validacao": calcular_metricas(y_va, prev_va, classes, positiva),
        }
        melhores[nome] = busca.best_estimator_
        print(f"  {nome:40s} CV F1 macro {resultados[nome]['cv_f1_macro_media']:.3f} "
              f"(±{resultados[nome]['cv_f1_macro_desvio']:.3f}) | validação F1 macro "
              f"{resultados[nome]['validacao']['f1_macro']:.3f}")

    concorrentes = [n for n in resultados if n != NOME_BASELINE]
    escolhido = max(concorrentes, key=lambda n: (resultados[n]["validacao"]["f1_macro"],
                                                  resultados[n]["cv_f1_macro_media"]))
    print(f"  Modelo escolhido pela validação: {escolhido}")

    # reajusta todos em treino+validação e mede UMA vez no teste
    finais = {}
    for nome, est in melhores.items():
        final = clone(est).fit(X_tv, y_tv)
        finais[nome] = final
        prob_pos = None
        if positiva is not None:
            prob_pos = final.predict_proba(X_te)[:, list(final.classes_).index(positiva)]
        resultados[nome]["teste"] = calcular_metricas(y_te, final.predict(X_te), classes, positiva, prob_pos)

    modelo_final = finais[escolhido]
    limiar_info = None
    if positiva is not None:
        k_tv = int(max(2, min(5, y_tv.value_counts().min())))
        folds_tv = StratifiedKFold(n_splits=k_tv, shuffle=True, random_state=RANDOM_STATE)
        prob_cv = cross_val_predict(clone(melhores[escolhido]), X_tv, y_tv, cv=folds_tv, method="predict_proba")
        idx_pos = sorted(y_tv.unique()).index(positiva)
        limiar_info = escolher_limiar(y_tv, prob_cv[:, idx_pos], positiva, args.custo_fp)
        prob_te = modelo_final.predict_proba(X_te)[:, list(modelo_final.classes_).index(positiva)]
        negativa = [c for c in classes if c != positiva][0]
        prev_limiar = np.where(prob_te >= limiar_info["limiar"], positiva, negativa)
        limiar_info["teste"] = calcular_metricas(y_te, prev_limiar, classes, positiva, prob_te)
        print(f"  Limiar escolhido (custo FP={args.custo_fp:g}x FN): {limiar_info['limiar']:.2f} | "
              f"FAR no teste {limiar_info['teste']['taxa_falsa_aceitacao']:.3f}, "
              f"FRR {limiar_info['teste']['taxa_falsa_rejeicao']:.3f}")

    # interpretabilidade
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(modelo_final, X_te, y_te, scoring="f1_macro", n_repeats=30,
                                      random_state=RANDOM_STATE, n_jobs=-1)
    importancias = sorted(
        [{"variavel": c, "media": float(m), "desvio": float(s)}
         for c, m, s in zip(X.columns, perm.importances_mean, perm.importances_std)],
        key=lambda d: d["media"], reverse=True)
    nativa = importancia_nativa(modelo_final, numericas, categoricas)

    # análise de erros
    prev_te = modelo_final.predict(X_te)
    proba_te = modelo_final.predict_proba(X_te)
    erros = X_te.copy()
    erros["classe_real"] = y_te.values
    erros["classe_prevista"] = prev_te
    erros["probabilidade_prevista"] = proba_te.max(axis=1).round(3)
    erros = erros[erros["classe_real"] != erros["classe_prevista"]]
    pares = erros.groupby(["classe_real", "classe_prevista"]).size().sort_values(ascending=False)
    resumo_erros = {
        "total_teste": int(len(X_te)),
        "total_erros": int(len(erros)),
        "pares_mais_comuns": [{"real": r, "previsto": p, "quantidade": int(q)} for (r, p), q in pares.items()],
        "probabilidade_media_nos_erros": float(erros["probabilidade_prevista"].mean()) if len(erros) else None,
        "probabilidade_media_nos_acertos": float(proba_te.max(axis=1)[prev_te == y_te.values].mean())
        if (prev_te == y_te.values).any() else None,
    }

    os.makedirs(args.saida_resultados, exist_ok=True)
    os.makedirs(args.saida_modelos, exist_ok=True)
    erros.to_csv(os.path.join(args.saida_resultados, f"erros_{chave}.csv"), index=False, encoding="utf-8-sig")

    # gráficos
    figuras = {}
    contagem = y.value_counts()
    figuras["distribuicao"] = f"distribuicao_{chave}.png"
    graficos.distribuicao_classes(list(contagem.index), list(contagem.values),
                                  os.path.join(args.saida_resultados, figuras["distribuicao"]),
                                  "Distribuição das classes (base completa)")
    nomes = list(resultados)
    figuras["comparacao"] = f"comparacao_{chave}.png"
    graficos.comparacao_modelos(nomes, [resultados[n]["validacao"]["f1_macro"] for n in nomes], escolhido,
                                os.path.join(args.saida_resultados, figuras["comparacao"]),
                                "F1 macro na validação (em azul, o escolhido)")
    figuras["matriz"] = f"matriz_{chave}.png"
    graficos.matriz_confusao(resultados[escolhido]["teste"]["matriz_confusao"], classes,
                             os.path.join(args.saida_resultados, figuras["matriz"]),
                             f"Matriz de confusão no teste: {escolhido}")
    figuras["importancia"] = f"importancia_{chave}.png"
    graficos.importancia([d["variavel"] for d in importancias], [d["media"] for d in importancias],
                         [d["desvio"] for d in importancias],
                         os.path.join(args.saida_resultados, figuras["importancia"]),
                         "Importância por permutação (teste)")
    if positiva is not None and len(set(y_te)) == 2:
        prob_te = modelo_final.predict_proba(X_te)[:, list(modelo_final.classes_).index(positiva)]
        fpr, tpr, _ = roc_curve(np.asarray(y_te) == positiva, prob_te)
        t = limiar_info["teste"]
        figuras["roc"] = f"roc_{chave}.png"
        graficos.curva_roc(fpr, tpr, resultados[escolhido]["teste"].get("roc_auc", float("nan")),
                           os.path.join(args.saida_resultados, figuras["roc"]),
                           f"Curva ROC no teste: {escolhido}",
                           ponto=(t["taxa_falsa_aceitacao"], 1 - t["taxa_falsa_rejeicao"],
                                  f"limiar {limiar_info['limiar']:.2f}"))

    # esquema das variáveis para a API e o formulário da página Modelo
    esquema = []
    for col in X.columns:
        if col in numericas:
            esquema.append({"nome": col, "tipo": "numerica", "min": float(X_tv[col].min()),
                            "max": float(X_tv[col].max()), "referencia": float(X_tv[col].median())})
        else:
            opcoes = sorted(X_tv[col].dropna().astype(str).unique().tolist())
            moda = X_tv[col].mode(dropna=True)
            esquema.append({"nome": col, "tipo": "categorica", "opcoes": opcoes,
                            "referencia": str(moda.iloc[0]) if len(moda) else None})

    pacote = {
        "tarefa": chave,
        "titulo": cfg["titulo"],
        "modelo_nome": escolhido,
        "pipeline": modelo_final,
        "classes": classes,
        "classe_positiva": positiva,
        "limiar": limiar_info["limiar"] if limiar_info else None,
        "variaveis": esquema,
        "aviso": AVISO_DADOS,
        "versao_sklearn": sklearn.__version__,
        "treinado_em": dt.datetime.now().isoformat(timespec="seconds"),
    }
    caminho_modelo = os.path.join(args.saida_modelos, f"{chave}.joblib")
    joblib.dump(pacote, caminho_modelo)
    print(f"  Modelo salvo em {os.path.relpath(caminho_modelo, RAIZ)}")

    return {
        "titulo": cfg["titulo"],
        "aba": nome_aba,
        "alvo": alvo,
        "tabelas_juntadas": juntadas,
        "linhas": int(len(X)),
        "variaveis_usadas": list(X.columns),
        "variaveis_numericas": numericas,
        "variaveis_categoricas": categoricas,
        "preparacao": info_var,
        "alvo_info": info_alvo,
        "distribuicao_classes": contagem.to_dict(),
        "classes": classes,
        "classe_positiva": positiva,
        "divisao": {"treino": len(X_tr), "validacao": len(X_va), "teste": len(X_te), "dobras_cv": k},
        "suspeitas_vazamento": suspeitas,
        "modelos": resultados,
        "modelo_escolhido": escolhido,
        "criterio_escolha": "maior F1 macro na validação (desempate pela média da validação cruzada)",
        "limiar": limiar_info,
        "importancia_permutacao": importancias,
        "importancia_nativa": nativa,
        "erros": resumo_erros,
        "figuras": figuras,
        "arquivo_modelo": os.path.relpath(caminho_modelo, RAIZ).replace("\\", "/"),
    }


# ----------------------------------------------------------------------------
# relatório em Markdown
# ----------------------------------------------------------------------------

def _pct(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def _num(v, casas=3):
    return "-" if v is None else f"{v:.{casas}f}"


def escrever_relatorio(metricas, caminho):
    L = ["# SIGA: relatório do modelo supervisionado", "",
         f"> {metricas['aviso']}", "",
         f"Gerado em {metricas['gerado_em']} a partir de `{metricas['fonte_dados']}` "
         f"(scikit-learn {metricas['versao_sklearn']}, random_state={metricas['random_state']}).", ""]
    for chave, r in metricas["tarefas"].items():
        L += [f"## {r['titulo']}", "",
              f"Aba `{r['aba']}`, alvo `{r['alvo']}`, {r['linhas']} linhas. "
              f"Tabelas de apoio juntadas: {', '.join(r['tabelas_juntadas']) or 'nenhuma'}.", "",
              f"Divisão estratificada: treino {r['divisao']['treino']}, validação {r['divisao']['validacao']}, "
              f"teste {r['divisao']['teste']} (validação cruzada com {r['divisao']['dobras_cv']} dobras no treino).", "",
              "Distribuição das classes: " + ", ".join(f"{k} = {v}" for k, v in r["distribuicao_classes"].items()) + ".", ""]
        if r["alvo_info"].get("binarizacao"):
            L += [r["alvo_info"]["binarizacao"], ""]
        if r["alvo_info"].get("agrupadas_em_outros"):
            L += [f"Classes com menos de {MIN_POR_CLASSE} exemplos agrupadas em 'Outros': "
                  f"{r['alvo_info']['agrupadas_em_outros']}.", ""]
        L += ["Variáveis usadas: " + ", ".join(f"`{v}`" for v in r["variaveis_usadas"]) + ".", ""]
        if r["preparacao"]["removidas"]:
            L += ["Colunas removidas: " + "; ".join(f"`{d['coluna']}` ({d['motivo']})"
                                                     for d in r["preparacao"]["removidas"]) + ".", ""]
        if r["suspeitas_vazamento"]:
            L += ["**Atenção, possível vazamento:** " + "; ".join(
                f"`{s['coluna']}` sozinha tem acurácia balanceada de {_pct(s['acuracia_balanceada_sozinha'])}"
                for s in r["suspeitas_vazamento"]) + ".", ""]
        L += ["### Comparação dos modelos", "",
              "| Modelo | CV F1 macro (média ± desvio) | Validação F1 macro | Teste acurácia | Teste F1 macro |",
              "|---|---|---|---|---|"]
        for nome, m in r["modelos"].items():
            marca = " **(escolhido)**" if nome == r["modelo_escolhido"] else ""
            L.append(f"| {nome}{marca} | {_num(m['cv_f1_macro_media'])} ± {_num(m['cv_f1_macro_desvio'])} | "
                     f"{_num(m['validacao']['f1_macro'])} | {_pct(m['teste']['acuracia'])} | {_num(m['teste']['f1_macro'])} |")
        esc = r["modelos"][r["modelo_escolhido"]]
        L += ["", f"Critério de escolha: {r['criterio_escolha']}. Hiperparâmetros: "
                  f"`{esc['melhores_hiperparametros']}`.", "",
              "### Métricas do modelo escolhido no teste", "",
              f"Acurácia {_pct(esc['teste']['acuracia'])}, acurácia balanceada "
              f"{_pct(esc['teste']['acuracia_balanceada'])}, precisão macro {_num(esc['teste']['precisao_macro'])}, "
              f"recall macro {_num(esc['teste']['recall_macro'])}, F1 macro {_num(esc['teste']['f1_macro'])}.", "",
              "| Classe | Precisão | Recall | F1 | Suporte |", "|---|---|---|---|---|"]
        for c, pc in esc["teste"]["por_classe"].items():
            L.append(f"| {c} | {_num(pc['precisao'])} | {_num(pc['recall'])} | {_num(pc['f1'])} | {pc['suporte']} |")
        if r["limiar"]:
            t = r["limiar"]["teste"]
            L += ["", f"Classe positiva (decisão de liberar): **{r['classe_positiva']}**. Com o limiar padrão 0,5: "
                      f"taxa de falsa aceitação {_pct(esc['teste']['taxa_falsa_aceitacao'])}, taxa de falsa rejeição "
                      f"{_pct(esc['teste']['taxa_falsa_rejeicao'])}, AUC {_num(esc['teste'].get('roc_auc'))}.",
                  "", f"Limiar escolhido por validação cruzada em treino+validação, minimizando "
                      f"{r['limiar']['custo_fp']:g} × FP + 1 × FN: **{r['limiar']['limiar']:.2f}**. No teste: "
                      f"falsa aceitação {_pct(t['taxa_falsa_aceitacao'])} ({t['fp']} casos), falsa rejeição "
                      f"{_pct(t['taxa_falsa_rejeicao'])} ({t['fn']} casos), F1 macro {_num(t['f1_macro'])}."]
        base = r["modelos"][NOME_BASELINE]["teste"]
        L += ["", f"Linha de base no teste: acurácia {_pct(base['acuracia'])}, F1 macro {_num(base['f1_macro'])}.", "",
              "### Interpretabilidade", "",
              "Importância por permutação no teste (queda do F1 macro ao embaralhar cada variável, 30 repetições):", ""]
        for d in r["importancia_permutacao"][:8]:
            L.append(f"- `{d['variavel']}`: {d['media']:.4f} ± {d['desvio']:.4f}")
        e = r["erros"]
        L += ["", "### Análise de erros", "",
              f"{e['total_erros']} erros em {e['total_teste']} exemplos de teste. "
              + ("Pares mais comuns: " + "; ".join(f"real {p['real']} → previsto {p['previsto']} ({p['quantidade']})"
                                                   for p in e["pares_mais_comuns"][:5]) + ". " if e["pares_mais_comuns"] else "")
              + (f"Probabilidade média nos erros {_num(e['probabilidade_media_nos_erros'])} contra "
                 f"{_num(e['probabilidade_media_nos_acertos'])} nos acertos." if e["probabilidade_media_nos_erros"] else ""),
              f"Lista completa em `ml/resultados/erros_{chave}.csv`.", "",
              "### Gráficos", ""]
        for rotulo, arq in r["figuras"].items():
            L.append(f"![{rotulo}]({arq})")
        L.append("")
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------

def _pares(lista, nome):
    saida = {}
    for item in lista or []:
        if "=" not in item:
            raise SystemExit(f"Use {nome} tarefa=coluna (recebi '{item}')")
        tarefa, coluna = item.split("=", 1)
        saida.setdefault(tarefa.strip(), []).append(coluna.strip())
    return saida


def main(argv=None):
    p = argparse.ArgumentParser(description="Treina e avalia os modelos supervisionados do SIGA (dados fictícios).")
    p.add_argument("--excel", help="caminho da planilha (padrão: primeiro .xlsx em dados/)")
    p.add_argument("--listar", action="store_true", help="só mostra abas e colunas e sai")
    p.add_argument("--tarefa", choices=list(TAREFAS), help="treina só uma tarefa")
    p.add_argument("--alvo", action="append", help="força a coluna-alvo: tarefa=coluna")
    p.add_argument("--remover", action="append", help="remove uma variável: tarefa=coluna (pode repetir)")
    p.add_argument("--custo-fp", type=float, default=CUSTO_FP_PADRAO,
                   help="peso do falso positivo (liberar indevidamente) em relação ao falso negativo")
    p.add_argument("--saida-modelos", default=PASTA_MODELOS)
    p.add_argument("--saida-resultados", default=PASTA_RESULTADOS)
    args = p.parse_args(argv)
    args.alvo = {k: v[-1] for k, v in _pares(args.alvo, "--alvo").items()}
    args.remover = _pares(args.remover, "--remover")

    planilha = achar_planilha(args.excel)
    abas = ler_planilha(planilha)
    print(f"Planilha: {planilha}")
    if args.listar:
        for nome, df in abas.items():
            print(f"\n[{nome}] {len(df)} linhas")
            for col in df.columns:
                exemplos = df[col].dropna().astype(str).unique()[:4]
                print(f"  - {col:35s} {str(df[col].dtype):10s} ex.: {', '.join(exemplos)}")
        return 0

    print(AVISO_DADOS)
    tarefas = {args.tarefa: TAREFAS[args.tarefa]} if args.tarefa else TAREFAS
    resultados = {}
    for chave, cfg in tarefas.items():
        r = treinar_tarefa(chave, cfg, abas, args)
        if r:
            resultados[chave] = r
    if not resultados:
        print("\nNenhuma tarefa pôde ser treinada.")
        return 1

    caminho_json = os.path.join(args.saida_resultados, "metricas.json")
    anteriores = {}
    if args.tarefa and os.path.exists(caminho_json):
        with open(caminho_json, encoding="utf-8") as f:
            anteriores = json.load(f).get("tarefas", {})
    anteriores.update(resultados)
    metricas = {
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
        "fonte_dados": os.path.basename(planilha),
        "aviso": AVISO_DADOS,
        "random_state": RANDOM_STATE,
        "versao_sklearn": sklearn.__version__,
        "custo_fp": args.custo_fp,
        "tarefas": anteriores,
    }
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(_json(metricas), f, ensure_ascii=False, indent=2)
    escrever_relatorio(_json(metricas), os.path.join(args.saida_resultados, "relatorio.md"))
    print(f"\nMétricas: {os.path.relpath(caminho_json, RAIZ)}")
    print(f"Relatório: {os.path.relpath(os.path.join(args.saida_resultados, 'relatorio.md'), RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
