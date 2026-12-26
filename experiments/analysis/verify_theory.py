"""Numerical check of Propositions 1 and 2 (Appendix F) and of the gradient identity of Eq. 4.

The quadratic-model identities of the two propositions of the paper are checked on 25 random
instances, each with a block-diagonal and with a full curvature matrix, 50 in all. The
identities are the nesting of the tensor-wise, layer-wise, and global minima, the gap
identity of Eq. 7, and, for the block-diagonal curvature, the curvature-weighted mean of the
tied optimum and the spread of Eq. 6. The coefficient-gradient identity is checked by
automatic differentiation on a small network. Every check raises on failure, so the script
also checks under ``python -O``.

    python experiments/analysis/verify_theory.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.utils.checks import run_command  # noqa: E402

INSTANCES = 25
TENSORS = 12
#: Four "layers" of three tensors each, the tying pattern of the layer-wise class.
GROUPS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])


def check(condition, message) -> None:
    if not condition:
        raise AssertionError(message)


def random_instance(dims, block_diag, seed):
    """Return the curvature H, gradient g, and endpoint differences Delta_p of one instance."""
    r = np.random.default_rng(seed)
    d = sum(dims)
    # PSD curvature H = B B^T + eps I, optionally block-diagonal across tensors.
    if block_diag:
        blocks = []
        for m in dims:
            b = r.standard_normal((m, m))
            blocks.append(b @ b.T + 0.1 * np.eye(m))
        h = np.zeros((d, d))
        o = 0
        for m, block in zip(dims, blocks):
            h[o : o + m, o : o + m] = block
            o += m
    else:
        b = r.standard_normal((d, d))
        h = b @ b.T + 0.1 * np.eye(d)
    g = r.standard_normal(d)
    deltas = [r.standard_normal(m) * r.uniform(0.1, 3.0) for m in dims]  # heterogeneous |Delta_p|
    return h, g, deltas


def quad(h, g, deltas, alpha):
    step = np.concatenate([a * dl for a, dl in zip(alpha, deltas)])
    return g @ step + 0.5 * step @ h @ step


def coefficients(h, g, deltas):
    """Return A_pq = Delta_p^T H_pq Delta_q and b_p = <g_p, Delta_p> of Eq. 5."""
    jac = np.zeros((len(g), len(deltas)))
    o = 0
    for p, dl in enumerate(deltas):
        jac[o : o + len(dl), p] = dl
        o += len(dl)
    return jac.T @ h @ jac, jac.T @ g


def check_quadratic_identities() -> int:
    """Check the identities of Propositions 1 and 2 on each random instance and return the count."""
    rng = np.random.default_rng(0)
    tying = np.zeros((TENSORS, 4))
    tying[np.arange(TENSORS), GROUPS] = 1.0
    checks = 0
    for seed in range(INSTANCES):
        dims = [int(x) for x in rng.integers(2, 9, size=TENSORS)]
        for block_diag in (True, False):
            h, g, deltas = random_instance(dims, block_diag, 100 + seed)
            a, b = coefficients(h, g, deltas)
            check(np.all(np.linalg.eigvalsh(a) > -1e-9), "A is not positive semidefinite")
            a_tensor = -np.linalg.solve(a, b)
            gamma_layer = -np.linalg.solve(tying.T @ a @ tying, tying.T @ b)
            a_layer = tying @ gamma_layer
            one = np.ones(TENSORS)
            a_global = -(one @ b) / (one @ a @ one) * one

            def q(alpha):
                return quad(h, g, deltas, alpha)

            check(
                abs(q(a_tensor) - (b @ a_tensor + 0.5 * a_tensor @ a @ a_tensor)) < 1e-8,
                "closed form disagrees with the quadratic in parameter space",
            )
            check(
                q(a_tensor) <= q(a_layer) + 1e-9 and q(a_layer) <= q(a_global) + 1e-9,
                "minima are not nested: tensor-wise <= layer-wise <= global",
            )
            for a_tied in (a_layer, a_global):
                gap, predicted = (
                    q(a_tied) - q(a_tensor),
                    0.5 * (a_tied - a_tensor) @ a @ (a_tied - a_tensor),
                )
                check(
                    abs(gap - predicted) < 1e-8 * max(1, abs(gap)),
                    f"gap identity: {gap} vs {predicted}",
                )
            # A numerical search over the tied class cannot beat its closed form.
            best = min(
                q(tying @ (gamma_layer + 1e-3 * np.random.default_rng(k).standard_normal(4)))
                for k in range(200)
            )
            check(best >= q(a_layer) - 1e-9, "a perturbed tied point beats the tied optimum")
            if block_diag:
                c = np.diag(a)
                check(np.allclose(a, np.diag(c)), "block-diagonal H gives a non-diagonal A")
                check(np.allclose(a_tensor, -b / c), "tensor-wise optimum is not -b_p / c_p")
                for group in range(4):
                    idx = GROUPS == group
                    check(
                        abs(gamma_layer[group] - (c[idx] @ a_tensor[idx]) / c[idx].sum()) < 1e-9,
                        "tied optimum is not the curvature-weighted mean",
                    )
                abar = (c @ a_tensor) / c.sum()
                check(
                    abs(a_global[0] - abar) < 1e-9,
                    "global optimum is not the curvature-weighted mean",
                )
                check(
                    abs((q(a_global) - q(a_tensor)) - 0.5 * np.sum(c * (a_tensor - abar) ** 2))
                    < 1e-8,
                    "global gap is not the curvature-weighted spread",
                )
                within = sum(
                    0.5
                    * np.sum(
                        c[GROUPS == group] * (a_tensor[GROUPS == group] - gamma_layer[group]) ** 2
                    )
                    for group in range(4)
                )
                check(
                    abs((q(a_layer) - q(a_tensor)) - within) < 1e-8,
                    "layer-wise gap is not the within-group spread",
                )
            checks += 1
    return checks


def check_gradient_identity() -> None:
    """Check the gradient identity of Eq. 4 on a small network.

    The identity is dL/dbeta_p = alpha_p (1 - alpha_p) <grad_theta L, Delta_p>.
    """
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3))
    un = {k: v.detach().clone() + 0.3 * torch.randn_like(v) for k, v in net.named_parameters()}
    reg = {k: v.detach().clone() for k, v in net.named_parameters()}
    x, y = torch.randn(16, 5), torch.randint(0, 3, (16,))
    beta = {k: torch.nn.Parameter(torch.randn(())) for k in reg}
    blended = {
        k: torch.sigmoid(beta[k]) * un[k] + (1 - torch.sigmoid(beta[k])) * reg[k] for k in reg
    }
    loss = torch.nn.functional.cross_entropy(torch.func.functional_call(net, blended, (x,)), y)
    grads_beta = torch.autograd.grad(loss, list(beta.values()), retain_graph=True)
    # An independent computation of <grad_theta L, Delta_p> at the blended point.
    theta = {k: v.detach().clone().requires_grad_(True) for k, v in blended.items()}
    loss_theta = torch.nn.functional.cross_entropy(torch.func.functional_call(net, theta, (x,)), y)
    grads_theta = torch.autograd.grad(loss_theta, list(theta.values()))
    for (key, grad_beta), grad_theta in zip(zip(beta, grads_beta), grads_theta):
        a = torch.sigmoid(beta[key]).item()
        predicted = a * (1 - a) * float((grad_theta * (un[key] - reg[key])).sum())
        check(
            abs(float(grad_beta) - predicted) < 1e-6 * max(1.0, abs(predicted)),
            f"{key}: dL/dbeta {float(grad_beta)} vs {predicted}",
        )


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    checks = check_quadratic_identities()
    print(
        f"quadratic-model identities verified on {checks} random instances (block-diagonal and full curvature)"
    )
    check_gradient_identity()
    print("coefficient-gradient identity (Eq. 4) verified by autograd on a small network")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    run_command(main)
