"""Testes offline do dashboard, com linhas sintéticas e Streamlit simulado.

Execução (a partir da pasta llm-inspector):
    python -m unittest discover -s tests
"""

import calendar
import importlib
import runpy
import sys
import unittest
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from unittest import mock

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
HOME = RAIZ / "dashboard" / "Home.py"
_CAMINHO = list(sys.path)


def setUpModule():
    sys.path.insert(0, str(RAIZ))


def tearDownModule():
    sys.path[:] = _CAMINHO


def linha(id_, modelo, total_ms, tool_calls=None):
    return {
        "id": id_, "ts": 1_700_000_000 + id_, "path": "/api/chat", "model": modelo,
        "status": 200, "total_ms": total_ms, "ttft_ms": total_ms / 10, "load_ms": 0.0,
        "prompt_tokens": 10, "completion_tokens": 20, "tokens_per_s": 40.0,
        "tool_calls": tool_calls, "request_body": None, "response_text": "ok",
    }


LINHAS = [
    linha(5, "modelo-b", 60.0),
    linha(4, "modelo-b", 50.0),
    linha(3, "modelo-a", 300.0),
    linha(2, "modelo-a", 200.06, '[{"name": "ler", "arguments": "{}"}]'),
    linha(1, "modelo-a", 100.0),
]


class FusoSintetico(tzinfo):
    """UTC-5 antes do instante de transição e UTC-4 a partir dele, sem tzdata."""

    def __init__(self, transicao_utc):
        self.transicao_utc = transicao_utc

    def fromutc(self, dt):
        utc = dt.replace(tzinfo=None)
        desloc = timedelta(hours=-4 if utc >= self.transicao_utc else -5)
        return (utc + desloc).replace(tzinfo=self)

    def utcoffset(self, dt):
        parede = self.transicao_utc + timedelta(hours=-4)
        return timedelta(hours=-4 if dt.replace(tzinfo=None) >= parede else -5)


def rodar_home(versao):
    """Executa Home.py com um Streamlit simulado e devolve o simulado."""
    db = importlib.import_module("db")
    st = mock.MagicMock()
    st.__version__ = versao
    st.multiselect.side_effect = lambda rotulo, opcoes, default=None: default
    st.selectbox.side_effect = lambda rotulo, opcoes: opcoes[0]
    with mock.patch.dict(sys.modules, {"streamlit": st}):
        with mock.patch.object(db, "load_rows", return_value=LINHAS):
            runpy.run_path(str(HOME), run_name="__main__")
    return st


class TestLarguraDataframe(unittest.TestCase):
    def test_versoes_antigas_mantem_use_container_width(self):
        helpers = importlib.import_module("dashboard_helpers")
        for versao in ("1.35.0", "1.48.1", "1.9.0"):
            with self.subTest(versao=versao):
                self.assertEqual(
                    helpers.largura_dataframe(versao), {"use_container_width": True}
                )

    def test_versoes_novas_usam_width_stretch(self):
        helpers = importlib.import_module("dashboard_helpers")
        for versao in ("1.49.0", "1.50.0.dev0", "1.68.0", "1.100.0", "2.0.0"):
            with self.subTest(versao=versao):
                self.assertEqual(
                    helpers.largura_dataframe(versao), {"width": "stretch"}
                )


class TestHoraLocal(unittest.TestCase):
    def test_fuso_injetado_atravessa_horario_de_verao(self):
        helpers = importlib.import_module("dashboard_helpers")
        fuso = FusoSintetico(datetime(2024, 3, 10, 7, 0))
        antes = calendar.timegm((2024, 3, 10, 6, 30, 0))
        depois = calendar.timegm((2024, 3, 10, 7, 30, 0))
        epochs = pd.Series([antes, depois], index=[7, 3])

        obtido = helpers.hora_local(epochs, tz=fuso)

        self.assertEqual(
            obtido.tolist(), [datetime(2024, 3, 10, 1, 30), datetime(2024, 3, 10, 3, 30)]
        )
        self.assertEqual(obtido.index.tolist(), [7, 3])
        self.assertEqual(obtido.iloc[1] - obtido.iloc[0], timedelta(hours=2))
        utc = pd.to_datetime(epochs, unit="s")
        self.assertTrue((obtido != utc).all())


class TestHome(unittest.TestCase):
    def test_contagem_e_inteira_e_percentis_mantem_uma_casa(self):
        resumo = rodar_home("1.68.0").dataframe.call_args_list[0].args[0]
        contagem = resumo["requisições"]
        self.assertTrue(pd.api.types.is_integer_dtype(contagem))
        self.assertEqual([str(v) for v in contagem], ["3", "2"])
        self.assertTrue(pd.api.types.is_float_dtype(resumo["total p50"]))
        self.assertAlmostEqual(resumo.loc["modelo-a", "total p50"], 200.1)

    def test_streamlit_antigo_mantem_use_container_width(self):
        chamadas = rodar_home("1.48.1").dataframe.call_args_list
        self.assertEqual(len(chamadas), 3)
        for chamada in chamadas:
            self.assertIs(chamada.kwargs.get("use_container_width"), True)
            self.assertNotIn("width", chamada.kwargs)

    def test_streamlit_novo_usa_width_stretch(self):
        chamadas = rodar_home("1.49.0").dataframe.call_args_list
        self.assertEqual(len(chamadas), 3)
        for chamada in chamadas:
            self.assertEqual(chamada.kwargs.get("width"), "stretch")
            self.assertNotIn("use_container_width", chamada.kwargs)

    def test_when_usa_hora_local_do_processo(self):
        recentes = rodar_home("1.68.0").dataframe.call_args_list[1].args[0]
        esperado = [datetime.fromtimestamp(1_700_000_000 + i) for i in (5, 4, 3, 2, 1)]
        self.assertEqual(recentes["when"].tolist(), esperado)

    def test_home_nao_usa_use_container_width_direto(self):
        self.assertNotIn("use_container_width", HOME.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
