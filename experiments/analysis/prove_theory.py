"""Symbolic check of Propositions 1 and 2 (Appendix F) and of the gradient identity of Eq. 4.

verify_theory.py checks these statements on random instances. This script reduces the difference
of the two sides of each statement to zero with SymPy. It prints one line for each of the parts S1
to S7, with the residual that SymPy leaves, which is 0 when the statement holds. The exit code is
1 when a residual is not 0.

    S1  Eq. 7 for every alpha, the exact Taylor form of the quadratic of Eq. 5 around alpha*
    S2  the gradient of Eq. 5 in gamma after tying alpha = M gamma, for every tying pattern
    S3  the tied minimizer of Proposition 2 and Eq. 7 at it, for every tying pattern
    S4  the weighted mean and Eq. 6 for a diagonal A, for every tying pattern, and the variance
        form of Eq. 6 for one group
    S5  the same for a diagonal A and one group of n tensors, at any n
    S6  S1 for matrices of any size
    S7  Eq. 4 through the sigmoid of Eq. 1, for one tensor of 1, 2, or 3 entries and for two
        tensors of 2 entries each, printed as 2 + 2

The sizes are named constants below, each with a comment on what sets it. A larger size takes more
time and proves the same statements for more tensors.

The script decides identities, not every part of the two propositions. At a fixed size, a zero
residual proves the statement at that size for all values of the entries at which the inverses in
the statement exist, as they do for a positive definite A. S5 and S6 hold at any size. Each rests on
one rule that the script applies itself, the linearity of a finite sum in S5 and x^T A s = s^T A x
in S6, which holds because a number equals its transpose and A is symmetric. Inequalities are not
computed. The gap of Eq. 7 is nonnegative because it is a quadratic form with a positive
semidefinite matrix A, a stationary point is the minimizer because A is positive definite, and the
minima are ordered because the classes are nested. The remark after Proposition 2, on a singular A
and on the box constraint, is not checked. The written proof of the paper remains the general
argument. This script is its machine check, which proves each statement at the sizes below, and at
any size for S1 and, under a diagonal A, for one group.

    python experiments/analysis/prove_theory.py
"""

import argparse
import sys
from pathlib import Path

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.utils.checks import run_command

#: Tensor counts of S1 and S2. S2 takes every tying pattern of each count, 2, 5, and 15 of them.
#: A and the vectors of each claim are built from free symbols. The counts are set by choice and
#: not by cost, since both parts finish 5 tensors in a few seconds. S6 proves S1 at any count,
#: and no part proves S2 beyond these counts.
FREE_SIZES = (2, 3, 4)
#: Tensor counts of S3. Its claims hold the symbolic inverses of A and of M^T A M. Reducing the
#: claims of a pattern that ties two tensors takes about a second at 3 tensors and over a minute
#: at 4, so S3 stops one count below S1.
CLOSED_FORM_SIZES = (2, 3)
#: Tensor counts of S4, with every tying pattern of each count, 2, 5, 15, and 52 of them. A
#: diagonal A has one symbol per tensor, and each pattern reduces in a fraction of a second, so
#: the counts reach one above S1.
DIAGONAL_SIZES = (2, 3, 4, 5)
#: Entry counts of the tensors in each case of S7. The last case has two tensors, so that the
#: derivative in one logit has to ignore the other tensor.
TENSOR_SHAPES = ((1,), (2,), (3,), (2, 2))
#: The longest residual that a line prints, so that a failing line stays readable.
RESIDUAL_WIDTH = 160


def partitions(items):
    """Yield every tying pattern of ``items``, as a list of groups (the set partitions)."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for pattern in partitions(rest):
        yield [[first]] + pattern
        for k in range(len(pattern)):
            yield pattern[:k] + [[first] + pattern[k]] + pattern[k + 1 :]


def indicator(size, pattern):
    """Return the P x G matrix M of a tying pattern. M[p, k] is 1 when tensor p is in group k."""
    return sp.Matrix(size, len(pattern), lambda p, k: 1 if p in pattern[k] else 0)


def symmetric(size):
    """Return a symmetric matrix of free symbols.

    A_pq = Delta_p^T H_pq Delta_q of Eq. 5 is symmetric because H is.
    """
    return sp.Matrix(size, size, lambda p, q: sp.Symbol(f"a{min(p, q)}{max(p, q)}"))


def column(name, size):
    """Return a column of free symbols."""
    return sp.Matrix(size, 1, lambda p, _: sp.Symbol(f"{name}{p}"))


def quadratic(b, a, alpha):
    """Return Q(alpha) of Eq. 5, with the constant L(theta_reg) as the free symbol L0."""
    return sp.Symbol("L0") + (b.T * alpha)[0, 0] + (alpha.T * a * alpha)[0, 0] / 2


def listed(values):
    return ", ".join(map(str, values))


def joined(shape):
    return " + ".join(map(str, shape))


def nonzero(case, *claims):
    """Return [(case, residual)] for the first claim that does not reduce to 0, or an empty list.

    A claim is an expression, or a matrix or a list of them, that must be 0. SymPy reduces a
    rational function to its canonical form p/q, so the reduction decides a polynomial or a
    rational identity.
    """
    for claim in claims:
        for entry in claim if isinstance(claim, (sp.MatrixBase, list)) else [claim]:
            residual = sp.cancel(sp.together(entry))
            if residual != 0:
                return [(case, residual)]
    return []


def prove_gap_for_every_alpha():
    """Prove S1: Eq. 7 holds for every alpha.

    The quadratic of Eq. 5 equals its Taylor form around alpha*, which has no linear term
    (Appendix F.2, the proof).
    """
    failures = []
    for size in FREE_SIZES:
        a, star, alpha = symmetric(size), column("s", size), column("x", size)
        # alpha* = -A^-1 b is the same relation as b = -A alpha* for an invertible A.
        b = -a * star
        gap = quadratic(b, a, alpha) - quadratic(b, a, star)
        form = ((alpha - star).T * a * (alpha - star))[0, 0] / 2
        failures += nonzero(f"P = {size}", gap - form)
    return f"Eq. 7 for every alpha, P = {listed(FREE_SIZES)}", failures


def prove_tied_gradient():
    """Prove S2: with alpha = M gamma, the gradient of Eq. 5 in gamma is M^T b + M^T A M gamma.

    This is the step of the proof of Proposition 2 (Appendix F.2) that substitutes alpha = M gamma
    into Eq. 5 and sets the gradient in gamma to zero.
    """
    failures = []
    for size in FREE_SIZES:
        a, b = symmetric(size), column("b", size)
        for pattern in partitions(list(range(size))):
            m, gamma = indicator(size, pattern), column("g", len(pattern))
            gradient = sp.Matrix([sp.diff(quadratic(b, a, m * gamma), g) for g in gamma])
            claim = gradient - (m.T * b + m.T * a * m * gamma)
            failures += nonzero(f"P = {size}, groups {pattern}", claim)
    return f"gradient of Eq. 5 in gamma, every tying pattern, P = {listed(FREE_SIZES)}", failures


def prove_closed_form():
    """Prove S3: the gradient of S2 vanishes at the tied minimizer, and Eq. 7 holds there.

    The minimizer is gamma = -(M^T A M)^-1 M^T b and the tensor-wise one is alpha* = -A^-1 b,
    both as the paper prints them (Propositions 1 and 2).
    """
    failures = []
    for size in CLOSED_FORM_SIZES:
        a, b = symmetric(size), column("b", size)
        star = -a.inv() * b
        for pattern in partitions(list(range(size))):
            m = indicator(size, pattern)
            gamma = -(m.T * a * m).inv() * m.T * b
            tied = m * gamma
            stationary = m.T * b + m.T * a * m * gamma
            gap = quadratic(b, a, tied) - quadratic(b, a, star)
            form = ((tied - star).T * a * (tied - star))[0, 0] / 2
            failures += nonzero(f"P = {size}, groups {pattern}", stationary, gap - form)
    sizes = listed(CLOSED_FORM_SIZES)
    return f"tied minimizer and Eq. 7 at it, every tying pattern, P = {sizes}", failures


def diagonal_claims(c, b, pattern):
    """Return the claims of S4 for A = diag(c) and one tying pattern, each of which must be 0."""
    size, gamma = len(c), sp.Symbol("gamma")
    a = sp.diag(*c)
    star = sp.Matrix([-b[p] / c[p] for p in range(size)])
    tied, spread = sp.zeros(size, 1), 0
    # alpha*_p = -b_p / c_p makes the gradient of Eq. 5 vanish.
    claims = [a * star + b]
    for group in pattern:
        curvature = sum(c[p] for p in group)
        mean = sum(c[p] * star[p] for p in group) / curvature
        objective = sum(b[p] * gamma + c[p] * gamma**2 / 2 for p in group)
        # The mean makes the gradient of the group's objective vanish, and it equals -sum b / sum c.
        stationary = sp.diff(objective, gamma).subs(gamma, mean)
        claims += [stationary, mean + sum(b[p] for p in group) / curvature]
        spread += sum(c[p] * (star[p] - mean) ** 2 for p in group) / 2
        for p in group:
            tied[p] = mean
    claims.append(quadratic(b, a, tied) - quadratic(b, a, star) - spread)
    if len(pattern) == 1:
        weights = [c[p] / sum(c) for p in range(size)]
        average = sum(w * s for w, s in zip(weights, star))
        variance = sum(w * (s - average) ** 2 for w, s in zip(weights, star))
        claims.append(spread - sum(c) * variance / 2)
    return claims


def prove_diagonal_tying():
    """Prove S4: for A = diag(c), the weighted mean, Eq. 6, and for one group its variance form.

    The tensor-wise optima are alpha*_p = -b_p / c_p. The tied value of a group is the
    curvature-weighted mean of its optima, which equals -sum b / sum c. The gap between the tied
    and the tensor-wise minimum equals the spread of Eq. 6. For one group the spread is half the
    total curvature times the variance of alpha* under the weights c_p / sum c (Propositions 1 and
    2, Appendix F).
    """
    failures = []
    for size in DIAGONAL_SIZES:
        c = sp.symbols(f"c0:{size}", positive=True)
        b = sp.Matrix(sp.symbols(f"b0:{size}", real=True))
        for pattern in partitions(list(range(size))):
            failures += nonzero(f"P = {size}, groups {pattern}", *diagonal_claims(c, b, pattern))
    sizes = listed(DIAGONAL_SIZES)
    statement = (
        "diagonal A, weighted mean and Eq. 6 for every tying pattern, "
        f"variance form for one group, P = {sizes}"
    )
    return statement, failures


def over_group(summand, entries):
    """Return the sum of ``summand`` over the n tensors of a group, by linearity of a finite sum.

    ``entries`` are the symbols b_p and c_p of one tensor p. Each term of the expanded ``summand``
    splits into a factor free of p, which comes out of the sum, and a kernel that holds the
    entries. The sum of a kernel over p becomes a symbol named after it, and the sum of the
    kernel 1 is n. A false statement leaves sums that do not cancel, so it ends in a residual.
    """
    total = 0
    for term in sp.expand(summand).as_ordered_terms():
        factor, kernel = term.as_independent(*entries)
        total += factor * (sp.Symbol("n") if kernel == 1 else sp.Symbol(f"sum({kernel})"))
    return total


def prove_one_group_at_any_size():
    """Prove S5: the weighted mean, Eq. 6, and its variance form for one group of any size n.

    S5 takes the optima alpha*_p = -b_p / c_p as given, and S4 proves at its counts that they make
    the gradient of Eq. 5 vanish. The group enters through three sums only, of c_p, of b_p, and of
    b_p^2 / c_p, and no step depends on n.
    """
    b, c, gamma = sp.symbols("b c gamma")

    def total(summand):
        return over_group(summand, (b, c))

    star = -b / c
    sum_c = total(c)
    mean = total(c * star) / sum_c
    objective = total(b * gamma + c * gamma**2 / 2)
    spread = total(c * (star - gamma) ** 2 / 2).subs(gamma, mean)
    average = total(c / sum_c * star)
    variance = total(c / sum_c * (star - average) ** 2)
    claims = [
        mean + total(b) / sum_c,
        sp.diff(objective, gamma).subs(gamma, mean),
        objective.subs(gamma, mean) - total(b * star + c * star**2 / 2) - spread,
        spread - sum_c * variance / 2,
    ]
    statement = "diagonal A, weighted mean, Eq. 6 and variance form, one group of n tensors, any n"
    return statement, nonzero("any n", *claims)


def prove_gap_at_any_size():
    """Prove S6: S1 at any size, with A, alpha, and alpha* as noncommutative symbols."""
    a, x, s, x_t, s_t = sp.symbols("A x s xT sT", commutative=False)

    def form(alpha, alpha_t):
        # Q(alpha) without its constant, where b^T = -(A alpha*)^T = -alpha*^T A.
        return -s_t * a * alpha + alpha_t * a * alpha / 2

    residual = sp.expand(form(x, x_t) - form(s, s_t) - (x_t - s_t) * a * (x - s) / 2)
    # A number equals its transpose and A is symmetric, so x^T A s is s^T A x.
    residual = sp.expand(residual.subs(x_t * a * s, s_t * a * x))
    return "Eq. 7 for every alpha, any P", [("any P", residual)] if residual != 0 else []


def chain_rule_claims(shape):
    """Return the claims of S7 for tensors with the entry counts in ``shape``, one per tensor."""
    loss = sp.Function("L")
    logits = [sp.Symbol(f"beta{p}", real=True) for p in range(len(shape))]
    alphas = [1 / (1 + sp.exp(-logit)) for logit in logits]
    un = [sp.symbols(f"un{p}_0:{n}") for p, n in enumerate(shape)]
    reg = [sp.symbols(f"reg{p}_0:{n}") for p, n in enumerate(shape)]
    fused = [
        [alphas[p] * un[p][i] + (1 - alphas[p]) * reg[p][i] for i in range(n)]
        for p, n in enumerate(shape)
    ]
    flat = [entry for tensor in fused for entry in tensor]
    arguments = sp.symbols(f"y0:{len(flat)}")
    claims = []
    for p, n in enumerate(shape):
        first = sum(shape[:p])
        # The gradient of the loss in the entries of tensor p, taken at the fused point.
        at_fused = dict(zip(arguments, flat))
        gradient = [
            sp.diff(loss(*arguments), arguments[first + i]).subs(at_fused, simultaneous=True)
            for i in range(n)
        ]
        inner = sum(gradient[i] * (un[p][i] - reg[p][i]) for i in range(n))
        rule = alphas[p] * (1 - alphas[p]) * inner
        claims.append((sp.diff(loss(*flat), logits[p]) - rule).doit())
    return claims


def prove_coefficient_gradient():
    """Prove S7: Eq. 4 follows from Eq. 1 for any differentiable loss, through the sigmoid.

    The derivative of the sigmoid is alpha (1 - alpha). The derivative of the loss in the logit of
    tensor p is that factor times the inner product of the gradient in tensor p with the
    difference of its two endpoints, whatever the loss and the other tensors are.
    """
    logit = sp.Symbol("beta", real=True)
    sigmoid = 1 / (1 + sp.exp(-logit))
    failures = nonzero("sigmoid", sp.diff(sigmoid, logit) - sigmoid * (1 - sigmoid))
    for shape in TENSOR_SHAPES:
        failures += nonzero(f"entries {joined(shape)}", *chain_rule_claims(shape))
    shapes = listed(map(joined, TENSOR_SHAPES))
    return f"Eq. 4 through the sigmoid of Eq. 1, entries per tensor {shapes}", failures


PARTS = (
    ("S1", prove_gap_for_every_alpha),
    ("S2", prove_tied_gradient),
    ("S3", prove_closed_form),
    ("S4", prove_diagonal_tying),
    ("S5", prove_one_group_at_any_size),
    ("S6", prove_gap_at_any_size),
    ("S7", prove_coefficient_gradient),
)


def shown(failures):
    """Return the residual of a part as text for its line.

    The text is 0, or the first residual with its case and, when several cases fail, their number.
    """
    if not failures:
        return "0"
    case, residual = failures[0]
    text = str(residual)
    if len(text) > RESIDUAL_WIDTH:
        text = text[: RESIDUAL_WIDTH - 3] + "..."
    more = f", the first of {len(failures)} failing cases" if len(failures) > 1 else ""
    return f"{text} at {case}{more}"


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    failed = 0
    for name, prove in PARTS:
        statement, failures = prove()
        print(f"{name} {statement}: residual {shown(failures)}")
        failed += bool(failures)
    return 1 if failed else 0


if __name__ == "__main__":
    run_command(main)
