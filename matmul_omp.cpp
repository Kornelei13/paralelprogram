#include <omp.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <locale>


using namespace std;

bool readMatrix(const string& filename, int& N, vector<double>& mat) {
    ifstream fin(filename);
    if (!fin) { cerr << "Error: cannot open " << filename << "\n"; return false; }
    fin.imbue(locale::classic());
    fin >> N;
    mat.assign(N * N, 0.0);
    for (size_t i = 0; i < N * N; ++i) {
        if (!(fin >> mat[i])) {
            cerr << "Error: invalid data in " << filename << "\n";
            return false;
        }
    }
    return true;
}

bool writeMatrix(const string& filename, int N, const vector<double>& mat) {
    ofstream fout(filename);
    if (!fout) { cerr << "Error: cannot write to " << filename << "\n"; return false; }
    fout.imbue(locale::classic());
    fout << N << "\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            fout << setprecision(15) << mat[i * N + j] << (j == N - 1 ? "\n" : " ");
        }
    }
    return true;
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        cerr << "Usage: " << argv[0] << " <inputA> <inputB> <outputC>\n";
        return 1;
    }

    int N;
    vector<double> A, B;
    if (!readMatrix(argv[1], N, A)) return 1;
    int N2;
    if (!readMatrix(argv[2], N2, B)) return 1;
    if (N != N2) { cerr << "Error: matrix sizes mismatch\n"; return 1; }

    vector<double> C(N * N, 0.0);

    auto start = chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;

    writeMatrix(argv[3], N, C);

    long long flops = 2LL * N * N * N;
    double mem_mb = (3.0 * N * N * sizeof(double)) / (1024.0 * 1024.0);


    int threads_used = omp_get_max_threads();
    cout << "SIZE:" << N << "\n";
    cout << "THREADS:" << threads_used << "\n";
    cout << "TIME:" << fixed << setprecision(6) << elapsed.count() << "\n";
    cout << "FLOPS:" << flops << "\n";
    cout << "MEM_MB:" << fixed << setprecision(2) << mem_mb << "\n";

    return 0;
}