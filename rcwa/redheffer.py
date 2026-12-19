"""Redheffer star product — Lesson 05 & Coding Lesson 03.
Combines the scattering matrices of two layers into a single equivalent
S-matrix, accounting for the infinite internal reflections between them.
(This is NOT an ordinary matrix product.)
Each S-matrix is a 4-tuple: (S11, S12, S21, S22).
"""
import numpy as np


def redheffer_star(SA, SB):
    A11, A12, A21, A22 = SA
    B11, B12, B21, B22 = SB
    n = A11.shape[0]
    I = np.eye(n, dtype=complex)
    # D = A12 @ inv(I - B11 A22),  F = B21 @ inv(I - A22 B11)   (right-division via solve)
    D = np.linalg.solve((I - B11 @ A22).T, A12.T).T
    F = np.linalg.solve((I - A22 @ B11).T, B21.T).T
    S11 = A11 + D @ B11 @ A21
    S12 = D @ B12
    S21 = F @ A21
    S22 = B22 + F @ A22 @ B12
    return (S11, S12, S21, S22)


def transmit_cascade(first, layers, last, v):
    """S21 of first * layers[0] * ... * last applied to the vector v, without forming the full
    products: only the S22 blocks of the partial products (needed for the multiple reflections)
    and the transmitted vector are carried. first: (S21, S22) of the incidence-side matrix;
    layers: full 4-tuples; last: (S11, S21) of the exit-side matrix. Same result as
    redheffer_star products followed by S21 @ v, at less than half the cost - the reflection and
    the S11/S12 blocks are never needed when only the transmitted field is used."""
    from scipy.linalg import lu_factor, lu_solve
    A21, A22 = first
    w = A21 @ v
    for B11, B12, B21, B22 in layers:
        n = A22.shape[0]
        lu = lu_factor(np.eye(n, dtype=complex) - A22 @ B11, check_finite=False)
        w = B21 @ lu_solve(lu, w, check_finite=False)
        A22 = B22 + B21 @ lu_solve(lu, A22 @ B12, check_finite=False)
    B11, B21 = last
    n = A22.shape[0]
    lu = lu_factor(np.eye(n, dtype=complex) - A22 @ B11, check_finite=False)
    return B21 @ lu_solve(lu, w, check_finite=False)
