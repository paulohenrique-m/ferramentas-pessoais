"""CLI da calculadora de VRAM.

    python -m vram_calculator weights --model llama3.1-8b [--vram 16]
    python -m vram_calculator weights --params 8 --quant Q4_K_M
    python -m vram_calculator estimate --model qwen2.5-14b --quant Q4_K_M --context 8192 [--kv-cache q8_0]
    python -m vram_calculator compare [--monitor-url http://127.0.0.1:8765]
"""

import argparse

from .estimate import estimate_vram
from .kv_cache import KV_BYTES, MODEL_ARCH
from .monitor import MONITOR_URL, compare_with_monitor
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


def cmd_estimate(args) -> int:
    est = estimate_vram(args.model, args.quant, args.context, args.kv_cache, args.compute)
    print(est.format())
    arch = MODEL_ARCH[args.model]
    if args.context > arch.max_context:
        print(f"\naviso: {args.context} excede o contexto máximo do modelo ({arch.max_context}).")
    if args.vram:
        free = args.vram - est.total / GIB
        print(f"\nGPU de {args.vram:g} GiB: " + (f"sobram {free:.2f} GiB" if free >= 0 else f"faltam {-free:.2f} GiB"))
    return 0


def cmd_compare(args) -> int:
    try:
        results = compare_with_monitor(url=args.monitor_url, cache_type=args.kv_cache, compute_gib=args.compute)
    except RuntimeError as e:
        raise SystemExit(str(e))
    if not results:
        print("Nenhum modelo reconhecido carregado no Ollama (rode um modelo e tente de novo).")
        return 1
    print("\n\n".join(r.format() for r in results))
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

    e = sub.add_parser("estimate", help="pesos + KV cache + buffer para um contexto")
    e.add_argument("--model", required=True, choices=sorted(MODEL_ARCH))
    e.add_argument("--quant", default="Q4_K_M", type=str.upper, choices=sorted(QUANT_BPW))
    e.add_argument("--context", type=int, default=4096, help="tamanho do contexto em tokens")
    e.add_argument("--kv-cache", default="f16", choices=sorted(KV_BYTES), help="tipo do KV cache")
    e.add_argument("--compute", type=float, default=0.5, help="buffer de computação em GiB")
    e.add_argument("--vram", type=float, help="VRAM da GPU em GiB")
    e.set_defaults(fn=cmd_estimate)

    c = sub.add_parser("compare", help="compara a estimativa com a VRAM medida pelo pc-monitor")
    c.add_argument("--monitor-url", default=MONITOR_URL)
    c.add_argument("--kv-cache", default="f16", choices=sorted(KV_BYTES))
    c.add_argument("--compute", type=float, help="buffer de computação em GiB (padrão 0,5)")
    c.set_defaults(fn=cmd_compare)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
