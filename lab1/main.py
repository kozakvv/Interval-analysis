from itertools import product
import numpy as np

M1 = np.array([
    [0.95, 1.00],
    [1.05, 1.00],
    [1.10, 1.00]
])

M2 = np.array([
    [1.10, 0.90, 1.10],
    [1.40, 1.00, 0.80],
    [0.80, 1.40, 1.20]
])

TOL = 1e-10


def solve_rectangular(M, tomography):
    c_min = M[:, 0].min()
    c_max = M[:, 0].max()
    k = (c_min + c_max) / 2

    if tomography:
        delta = (c_max - c_min) / (c_max + c_min + 2)

        A = np.array([
            [k * (1 - delta), 1 - delta],
            [k, 1],
            [k * (1 + delta), 1 + delta]
        ])

        R = delta * np.ones_like(M)

    else:
        delta = (c_max - c_min) / 2

        A = np.array([
            [k, 1],
            [k, 1],
            [k, 1]
        ])

        R = delta * np.array([
            [1, 0],
            [1, 0],
            [1, 0]
        ])

    return R, delta, A


def solve_square(M):
    best_norm = 0.0

    for signs in product([-1.0, 1.0], repeat=3):
        x = np.linalg.solve(M, np.array(signs))
        best_norm = max(best_norm, np.linalg.norm(x, ord=1))

    delta = 1 / best_norm

    # При найденном радиусе делаем второй
    # и третий столбцы одинаковыми.
    A = M.copy()
    A[:, 1] = A[:, 2] = (M[:, 1] + M[:, 2]) / 2

    R = delta * np.ones_like(M)

    return R, delta, A


def check(name, M, R, delta, A):
    print(f'\n{name}')
    print(f'delta_min = {delta:.10f}')
    print("A' =\n", A)

    inside = np.all(np.abs(A - M) <= R + TOL)
    print('Принадлежность:', inside)

    rank = np.linalg.matrix_rank(A, tol=TOL)
    print('Ранг:', rank)
    print('Особенность:', rank < A.shape[1])


if __name__ == '__main__':
    R, delta, A = solve_rectangular(M1, False)
    check('A1: регрессия', M1, R, delta, A)

    R, delta, A = solve_rectangular(M1, True)
    check('A1: томография', M1, R, delta, A)

    R, delta, A = solve_square(M2)
    check('A2: квадратная матрица', M2, R, delta, A)