"""Ponderação por densidade com a aritmética usada na execução de referência.

A exponencial em precisão dupla usada pelo NumPy em AVX-512 veio da SVML
da Intel, copyright 1996–2023 Intel Corporation. A implementação escalar
abaixo usa a decomposição e as constantes de svml_z0_exp_d_ha.s distribuído
com NumPy 2.3.5. Consulte LICENSE-SVML.txt para os termos da adaptação.
"""

from decimal import Context, Decimal
import math

import numpy as np


_LOG2_E_TIMES_16 = float.fromhex("0x1.71547652b82fep+4")
_LN2_HIGH = float.fromhex("0x1.62e42fefa39efp-1")
_LN2_LOW = float.fromhex("0x1.abc9e3b39803fp-56")
_SCALAR_LIMIT = -float.fromhex("0x1.61da04cbafe44p+9")
_C6, _C5, _C4, _C3, _C2, _C1 = map(float.fromhex, (
    "0x1.7411836940c04p-10", "0x1.1101cbbc265c0p-7", "0x1.55557242d68fep-5",
    "0x1.5555553939732p-3", "0x1.000000000d008p-1", "0x1.fffffffffff70p-1",
))

# Parte principal e correção relativa de 2**(j/16), j = 0…15.
_EXP2_TABLE = tuple((float.fromhex(main), float.fromhex(tail)) for main, tail in (
    ("0x1.0000000000000p+0", "0x0.0p+0"),
    ("0x1.0b5586cf9890fp+0", "0x1.79aa65d837b6dp-54"),
    ("0x1.172b83c7d517bp+0", "-0x1.01b15eaa59348p-55"),
    ("0x1.2387a6e756238p+0", "0x1.68efde3a8a894p-54"),
    ("0x1.306fe0a31b715p+0", "0x1.34d754db0abb6p-55"),
    ("0x1.3dea64c123422p+0", "0x1.59f48a72a4c6dp-55"),
    ("0x1.4bfdad5362a27p+0", "0x1.690cebb7aafb0p-56"),
    ("0x1.5ab07dd485429p+0", "0x1.063e1e21c5409p-54"),
    ("0x1.6a09e667f3bcdp+0", "-0x1.3b3efbf5e2228p-54"),
    ("0x1.7a11473eb0187p+0", "-0x1.b32dcb94da51dp-56"),
    ("0x1.8ace5422aa0dbp+0", "0x1.db72fc1f0eab4p-55"),
    ("0x1.9c49182a3f090p+0", "0x1.1affc2b91ce27p-56"),
    ("0x1.ae89f995ad3adp+0", "0x1.c1a7792cb3387p-55"),
    ("0x1.c199bdd85529cp+0", "0x1.36eae30af0cb3p-56"),
    ("0x1.d5818dcfba487p+0", "0x1.4a385a63d07a7p-56"),
    ("0x1.ea4afa2a490dap+0", "-0x1.ff7128fd391f0p-55"),
))


def _exp_gaussiano(x, fma):
    # O ramo escalar extremo da SVML só alcança valores abaixo de 1e-307
    # neste domínio. Cada linha da matriz gaussiana contém 1 na diagonal.
    if x < _SCALAR_LIMIT:
        return math.exp(x)
    if x == 0:
        return 1.0
    scaled = x * _LOG2_E_TIMES_16
    k = math.floor(scaled)
    # Se o produto foi arredondado para um inteiro, confirme de qual lado
    # estava o valor antes de aplicar o arredondamento para baixo.
    if scaled == k and fma(x, _LOG2_E_TIMES_16, -scaled) < 0:
        k -= 1
    exponent, index = divmod(k, 16)
    n = k / 16.0
    r = fma(-n, _LN2_HIGH, x)
    r = fma(-n, _LN2_LOW, r)
    r2 = r * r
    p = fma(fma(_C6, r, _C5), r2, fma(_C4, r, _C3))
    p = fma(p, r2, fma(_C2, r, _C1))
    main, tail = _EXP2_TABLE[index]
    p = fma(p, r, tail)
    return math.ldexp(fma(main, p, main), exponent)


def pesos_espaciais(coordenadas):
    """Calcula os pesos IPW normalizados dos poços usados em um ajuste."""
    coords = np.ascontiguousarray(coordenadas, dtype=np.float64)
    delta = coords[:, None, :] - coords[None, :, :]
    exponent = -0.5 * np.sum(delta * delta, axis=-1) / (8000.0**2)

    # No Python 3.12, Decimal fornece a multiplicação e soma fundidas.
    # As operações do polinômio usam mantissas binárias de 53 bits e têm
    # magnitude moderada. O resultado é arredondado uma vez para float64.
    context = Context(prec=160)

    def fma_decimal(a, b, c):
        return float(context.fma(Decimal(a), Decimal(b), Decimal(c)))

    fma = getattr(math, "fma", fma_decimal)
    kernel = np.fromiter(
        (_exp_gaussiano(x, fma) for x in exponent.flat), dtype=np.float64,
        count=exponent.size,
    ).reshape(exponent.shape)
    density = (kernel / (2 * np.pi * 8000.0**2)).mean(axis=1)
    weights = 1 / (density + 0.05 * density.max())
    return weights * (len(coords) / weights.sum())
