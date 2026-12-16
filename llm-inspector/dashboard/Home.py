"""Dashboard Streamlit: latência por percentil, tokens/s e chamadas de ferramenta.

Execução (a partir da pasta llm-inspector):
    streamlit run dashboard/Home.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_helpers
import db  # noqa: E402

st.set_page_config(page_title="LLM Inspector", layout="wide")
st.title("LLM Inspector")
largura = dashboard_helpers.largura_dataframe(st.__version__)

rows = db.load_rows()
if not rows:
    st.info(
        "Nenhuma requisição registrada ainda. Suba o proxy "
        "(`uvicorn proxy.app:app --port 11435`) e aponte o cliente para ele."
    )
    st.stop()

df = pd.DataFrame(rows)
df["when"] = dashboard_helpers.hora_local(df["ts"])
df["model"] = df["model"].fillna("(desconhecido)")

models = sorted(df["model"].unique())
selected = st.multiselect("Modelos", models, default=models)
view = df[df["model"].isin(selected)]
if view.empty:
    st.warning("Nenhum modelo selecionado.")
    st.stop()

# --- Latência por percentil ---------------------------------------------------
st.subheader("Latência por percentil (ms)")
st.caption(
    "p50 = mediana. p95 e p99 mostram os piores casos. "
    "Total = tempo até a resposta completa. TTFT = tempo até o primeiro byte recebido."
)


def stats(group: pd.DataFrame) -> pd.Series:
    out = {"requisições": len(group)}
    for col, label in (("total_ms", "total"), ("ttft_ms", "ttft")):
        for p in (50, 95, 99):
            out[f"{label} p{p}"] = db.percentile(group[col].tolist(), p)
    out["tokens/s (mediana)"] = db.percentile(group["tokens_per_s"].tolist(), 50)
    return pd.Series(out)


summary = view.groupby("model").apply(stats, include_groups=False).round(1)
summary["requisições"] = summary["requisições"].astype(int)
st.dataframe(summary, **largura)

st.bar_chart(
    summary[["total p50", "total p95", "total p99"]],
    horizontal=True,
)

# --- Requisições recentes ------------------------------------------------------
st.subheader("Requisições recentes")
st.caption("Horários no fuso local desta máquina, onde o dashboard roda.")
recent = view[
    ["id", "when", "model", "path", "status", "total_ms", "ttft_ms",
     "prompt_tokens", "completion_tokens", "tokens_per_s"]
].head(200)
st.dataframe(recent.round(1), hide_index=True, **largura)

# --- Chamadas de ferramenta ------------------------------------------------------
tools = view[view["tool_calls"].notna()]
st.subheader(f"Chamadas de ferramenta ({len(tools)})")
if tools.empty:
    st.caption("Nenhuma chamada de ferramenta nas requisições filtradas.")
else:
    tool_rows = []
    for _, r in tools.iterrows():
        for call in json.loads(r["tool_calls"]):
            tool_rows.append(
                {"id": r["id"], "when": r["when"], "model": r["model"],
                 "tool": call.get("name"), "arguments": call.get("arguments")}
            )
    st.dataframe(pd.DataFrame(tool_rows), hide_index=True, **largura)

# --- Detalhe de uma requisição --------------------------------------------------
st.subheader("Detalhe")
chosen = st.selectbox("Requisição", view["id"].tolist())
item = view[view["id"] == chosen].iloc[0]


def show_json_or_text(label: str, raw):
    with st.expander(label):
        if raw is None:
            st.caption("(vazio)")
            return
        try:
            st.json(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            st.text(raw)


show_json_or_text("Corpo da requisição", item["request_body"])
with st.expander("Resposta (texto gerado)"):
    st.text(item["response_text"] or "(vazio)")
