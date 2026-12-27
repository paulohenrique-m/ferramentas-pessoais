"""Resultados do mini-benchmark (llm-lab/model_benchmark): taxa de acerto por modelo e tipo de tarefa.

Os dados chegam pela tabela benchmark_runs, que o próprio benchmark preenche:
    python -m model_benchmark -m gpt-oss:20b qwen2.5:7b      (a partir da pasta llm-lab)
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import db  # noqa: E402

st.set_page_config(page_title="LLM Inspector - Benchmark", layout="wide")
st.title("Benchmark de modelos")

rows = db.load_benchmark()
if not rows:
    st.info("Nenhuma execução de benchmark registrada ainda. Rode `python -m model_benchmark` na pasta llm-lab.")
    st.stop()

df = pd.DataFrame(rows)
df["when"] = pd.to_datetime(df["ts"], unit="s")

batches = df.groupby("batch")["when"].min().sort_values(ascending=False)
labels = {b: f"{b} ({w:%d/%m %H:%M})" for b, w in batches.items()}
chosen = st.multiselect("Execuções", list(batches.index), default=list(batches.index)[:1], format_func=labels.get)
view = df[df["batch"].isin(chosen)]
if view.empty:
    st.warning("Nenhuma execução selecionada.")
    st.stop()

errors = view[view["error"].notna()]
scored = view[view["error"].isna() & view["passed"].notna()].copy()
scored["passed"] = scored["passed"].astype(int)

st.subheader("Taxa de acerto por modelo")
st.caption(
    "Cada tarefa é verificada por regra (JSON válido com os campos esperados, igualdade exata ou regex). "
    "Poucas tarefas por tipo: uma só muda a taxa em vários pontos percentuais."
)
if scored.empty:
    st.warning("As execuções selecionadas não têm resultados válidos.")
else:
    by_kind = scored.pivot_table(index="model", columns="kind", values="passed", aggfunc="mean")
    by_kind["geral"] = scored.groupby("model")["passed"].mean()
    st.dataframe((by_kind * 100).round(0).astype("Int64").astype(str) + "%", width="stretch")

    st.subheader("Desempenho")
    perf = scored.groupby("model").agg(
        execuções=("passed", "size"),
        latência_mediana_ms=("wall_ms", "median"),
        tokens_por_s_mediana=("tokens_per_s", "median"),
        tokens_gerados_médios=("completion_tokens", "mean"),
    )
    st.dataframe(perf.round(1), width="stretch")
    st.caption("A latência inclui o carregamento do modelo na primeira chamada de cada execução.")

    failed = scored[scored["passed"] == 0]
    st.subheader(f"Falhas ({len(failed)})")
    if failed.empty:
        st.caption("Nenhuma falha nas execuções selecionadas.")
    else:
        st.dataframe(
            failed[["model", "task_id", "check_detail", "response"]].reset_index(drop=True),
            width="stretch", hide_index=True,
        )

if not errors.empty:
    st.subheader(f"Erros de execução ({len(errors)})")
    st.dataframe(errors[["model", "task_id", "error"]].reset_index(drop=True), width="stretch", hide_index=True)
