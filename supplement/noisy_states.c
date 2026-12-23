/* Density matrices of the ZZ and angle feature maps on 4 qubits under depolarizing noise.
 *
 * As in the repository (qml_app/noise.py), a depolarizing channel of probability p acts on every
 * qubit that a gate touches, either after or before the gate. PennyLane's convention:
 * rho -> (1 - p) rho + p/3 (X rho X + Y rho Y + Z rho Z).
 */
#include <complex.h>
#include <math.h>
#include <string.h>

#define DIM 16
typedef double complex cplx;

static inline int bit(int wire) { return 1 << (3 - wire); }

static void depolarize(cplx r[DIM][DIM], int wire, double p) {
    const int b = bit(wire);
    const double q = 4.0 * p / 3.0;
    if (p == 0) return;
    for (int i = 0; i < DIM; i++) {
        if (i & b) continue;
        for (int j = 0; j < DIM; j++) {
            if (j & b) continue;
            cplx a = r[i][j], d = r[i | b][j | b], mean = 0.5 * (a + d);
            r[i][j] = (1 - q) * a + q * mean;
            r[i | b][j | b] = (1 - q) * d + q * mean;
            r[i][j | b] *= 1 - q;
            r[i | b][j] *= 1 - q;
        }
    }
}

static void one_qubit(cplx r[DIM][DIM], int wire, const double u[2][2]) { /* real gate */
    const int b = bit(wire);
    for (int i = 0; i < DIM; i++) {
        if (i & b) continue;
        for (int j = 0; j < DIM; j++) {
            cplx x = r[i][j], y = r[i | b][j];
            r[i][j] = u[0][0] * x + u[0][1] * y;
            r[i | b][j] = u[1][0] * x + u[1][1] * y;
        }
    }
    for (int j = 0; j < DIM; j++) {
        if (j & b) continue;
        for (int i = 0; i < DIM; i++) {
            cplx x = r[i][j], y = r[i][j | b];
            r[i][j] = u[0][0] * x + u[0][1] * y;
            r[i][j | b] = u[1][0] * x + u[1][1] * y;
        }
    }
}

static void phase(cplx r[DIM][DIM], int wire, double angle) {
    const int b = bit(wire);
    const cplx f = cos(angle) + I * sin(angle);
    for (int i = 0; i < DIM; i++)
        for (int j = 0; j < DIM; j++)
            if (!!(i & b) != !!(j & b)) r[i][j] *= (i & b) ? f : conj(f);
}

static void cnot(cplx r[DIM][DIM], int control, int target) {
    const int c = bit(control), t = bit(target);
    cplx s[DIM][DIM];
    for (int i = 0; i < DIM; i++)
        for (int j = 0; j < DIM; j++)
            s[(i & c) ? i ^ t : i][(j & c) ? j ^ t : j] = r[i][j];
    memcpy(r, s, sizeof(s));
}

void states(int zz, long n, const double *x, int reps, double p, int before, cplx *out) {
    const double h = sqrt(0.5), hadamard[2][2] = {{h, h}, {h, -h}};
    for (long k = 0; k < n; k++, x += 4, out += DIM * DIM) {
        cplx r[DIM][DIM];
        memset(r, 0, sizeof(r));
        r[0][0] = 1;
#define GATE1(w, op) do { if (before) depolarize(r, w, p); op; if (!before) depolarize(r, w, p); } while (0)
#define GATE2(a, b, op) do { if (before) { depolarize(r, a, p); depolarize(r, b, p); } op; \
                             if (!before) { depolarize(r, a, p); depolarize(r, b, p); } } while (0)
        if (!zz) {
            for (int w = 0; w < 4; w++) {
                double c = cos(x[w] / 2), s = sin(x[w] / 2), ry[2][2] = {{c, -s}, {s, c}};
                GATE1(w, one_qubit(r, w, ry));
            }
        } else {
            for (int rep = 0; rep < reps; rep++) {
                for (int w = 0; w < 4; w++) {
                    GATE1(w, one_qubit(r, w, hadamard));
                    GATE1(w, phase(r, w, 2 * x[w]));
                }
                for (int i = 0; i < 4; i++)
                    for (int j = i + 1; j < 4; j++) {
                        GATE2(i, j, cnot(r, i, j));
                        GATE1(j, phase(r, j, 2 * (M_PI - x[i]) * (M_PI - x[j])));
                        GATE2(i, j, cnot(r, i, j));
                    }
            }
        }
        memcpy(out, r, sizeof(r));
    }
}
