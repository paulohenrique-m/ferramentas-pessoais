"""Funções auxiliares do dashboard: largura das tabelas e horário local."""

import re
from datetime import datetime

import pandas as pd


def largura_dataframe(versao: str) -> dict:
    """Argumentos de largura total para st.dataframe, conforme a versão do Streamlit.

    A partir da 1.49, use_container_width é obsoleto e width="stretch" o substitui.
    Antes disso, width só aceita inteiro, então mantém-se use_container_width.
    """
    achado = re.match(r"(\d+)\.(\d+)", versao)
    if achado and tuple(map(int, achado.groups())) >= (1, 49):
        return {"width": "stretch"}
    return {"use_container_width": True}


def hora_local(epochs: pd.Series, tz=None) -> pd.Series:
    """Converte epoch (segundos) para a hora local da máquina, sem informação de fuso.

    A conversão é feita valor a valor, então o horário de verão de cada data é
    respeitado. `tz` serve para os testes; com None vale o fuso local do processo.
    """
    horas = [datetime.fromtimestamp(float(t), tz).replace(tzinfo=None) for t in epochs]
    return pd.Series(horas, index=epochs.index)
