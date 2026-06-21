import math
import numpy as np

from emalign.tools.simplex_score_cpu import simplex_score_cpu


def simplex_cpu(
    grid: np.ndarray,
    init_solution: np.ndarray,
    crd: np.ndarray,
    dens: np.ndarray,
    slowera: np.ndarray,
    sgrid: float,
    class_grid: np.ndarray = None,
    class_dens: np.ndarray = None,
    class_weight: float = 0.0,
    random_state: np.random.Generator = None,
):
    """
    CPU implementation corresponding to simplex.f90.
    Returns:
        solution(6,), score
    """
    alpha = 1.0
    beta = 0.5
    score_converge = 0.1
    iter_max = 100
    cycle_max = 3
    ssize = 6

    if random_state is None:
        random_state = np.random.default_rng()

    solution = np.asarray(init_solution, dtype=np.float32).reshape(6).copy()
    best_score = 0.0

    for _cycle in range(cycle_max):
        p = np.zeros((ssize + 1, 6), dtype=np.float32)
        y = np.zeros((ssize + 1,), dtype=np.float32)
        p[0] = solution

        for i in range(1, ssize + 1):
            for j in range(6):
                step = 0.05 * math.pi if j < 3 else 1.0
                p[i, j] = solution[j] + 2.0 * (random_state.random() - 0.5) * step
            y[i] = np.float32(
                simplex_score_cpu(
                    grid,
                    p[i],
                    crd,
                    dens,
                    slowera,
                    sgrid,
                    class_grid=class_grid,
                    class_dens=class_dens,
                    class_weight=class_weight,
                )
            )
        y[0] = np.float32(
            simplex_score_cpu(
                grid,
                p[0],
                crd,
                dens,
                slowera,
                sgrid,
                class_grid=class_grid,
                class_dens=class_dens,
                class_weight=class_weight,
            )
        )

        for _it in range(iter_max):
            ilo = int(np.argmin(y))
            ihi = int(np.argmax(y))
            order = np.argsort(y)
            inhi = int(order[-2]) if order.shape[0] > 1 else ihi

            if abs(float(y[ihi]) - float(y[ilo])) <= score_converge:
                break

            pbar = np.mean(np.delete(p, ihi, axis=0), axis=0)
            pr = (1.0 + alpha) * pbar - alpha * p[ihi]
            ypr = np.float32(
                simplex_score_cpu(
                    grid,
                    pr,
                    crd,
                    dens,
                    slowera,
                    sgrid,
                    class_grid=class_grid,
                    class_dens=class_dens,
                    class_weight=class_weight,
                )
            )

            if ypr <= y[ilo]:
                prr = (1.0 + alpha) * pr - alpha * pbar
                yprr = np.float32(
                    simplex_score_cpu(
                        grid,
                        prr,
                        crd,
                        dens,
                        slowera,
                        sgrid,
                        class_grid=class_grid,
                        class_dens=class_dens,
                        class_weight=class_weight,
                    )
                )
                if yprr < y[ilo]:
                    p[ihi], y[ihi] = prr, yprr
                else:
                    p[ihi], y[ihi] = pr, ypr
            elif ypr >= y[inhi]:
                replaced = False
                if ypr < y[ihi]:
                    p[ihi], y[ihi] = pr, ypr
                    replaced = True

                prr = beta * p[ihi] + (1.0 - beta) * pbar
                yprr = np.float32(
                    simplex_score_cpu(
                        grid,
                        prr,
                        crd,
                        dens,
                        slowera,
                        sgrid,
                        class_grid=class_grid,
                        class_dens=class_dens,
                        class_weight=class_weight,
                    )
                )
                if yprr < y[ihi]:
                    p[ihi], y[ihi] = prr, yprr
                    replaced = True

                if not replaced:
                    for i in range(ssize + 1):
                        if i == ilo:
                            continue
                        p[i] = 0.5 * (p[i] + p[ilo])
                        y[i] = np.float32(
                            simplex_score_cpu(
                                grid,
                                p[i],
                                crd,
                                dens,
                                slowera,
                                sgrid,
                                class_grid=class_grid,
                                class_dens=class_dens,
                                class_weight=class_weight,
                            )
                        )
            else:
                p[ihi], y[ihi] = pr, ypr

        ilo = int(np.argmin(y))
        solution = p[ilo].copy()
        best_score = float(y[ilo])

    return solution.astype(np.float32, copy=False), best_score
