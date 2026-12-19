"""CLI da calculadora de VRAM.

    python -m vram_calculator weights --model llama3.1-8b [--vram 16]
    python -m vram_calculator weights --params 8 --quant Q4_K_M
"""

import argparse

from .weights import GIB, MODEL_PARAMS_B, QUANT_BPW, weights_bytes, weights_table


def _params(args) -> float:
    if args.params is not None:
        return args.params
    try:
        return MODEL_PARAMS_B[args.model]
    except KeyError:
        raise SystemExit(f"modelo desconhecido {args.model!r}; use --params ou um de: {', '.join(MODEL_PARAMS_B)}")


def cmd_weights(args) -> int:
    params = _params(args)
    if args.quant:
        print(f"{params:g}B em {args.quant.upper()}: {weights_bytes(params, args.quant) / GIB:.2f} GiB de pesos")
        return 0
    print(f"Pesos de um modelo de {params:g}B parâmetros" + (f" (VRAM disponível: {args.vram:g} GiB)" if args.vram else ""))
    print(f"\n  {'quant':<8}{'bpw':>6}{'GiB':>9}   cabe?")
    for r in weights_table(params, args.vram):
        fits = "" if r["fits"] is None else ("sim" if r["fits"] else "não")
        print(f"  {r['quant']:<8}{r['bpw']:>6.2f}{r['gib']:>9.2f}   {fits}")
    if args.vram:
        print("\n'cabe?' considera só os pesos; KV cache e buffers de computação ocupam mais VRAM.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vram_calculator", description="Estima a VRAM de LLMs locais.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("weights", help="memória dos pesos por quantização")
    g = w.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", choices=sorted(MODEL_PARAMS_B), help="modelo conhecido")
    g.add_argument("--params", type=float, help="parâmetros em bilhões (ex.: 8)")
    w.add_argument("--quant", choices=sorted(QUANT_BPW, key=str.upper), type=str.upper, help="mostra só esta quantização")
    w.add_argument("--vram", type=float, help="VRAM da GPU em GiB, para indicar o que cabe")
    w.set_defaults(fn=cmd_weights)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
