#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <locale>
#include <mpi.h>

using namespace std;

bool readMatrix(const string& filename, int& N, vector<double>& mat) {
    ifstream fin(filename);
    if (!fin) { 
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) cerr << "Error: cannot open " << filename << "\n"; 
        return false; 
    }
    fin.imbue(locale::classic());
    fin >> N;
    mat.assign(N * N, 0.0);
    for (size_t i = 0; i < N * N; ++i) {
        if (!(fin >> mat[i])) {
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank == 0) cerr << "Error: invalid data in " << filename << "\n";
            return false;
        }
    }
    return true;
}

bool writeMatrix(const string& filename, int N, const vector<double>& mat) {
    ofstream fout(filename);
    if (!fout) { 
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) cerr << "Error: cannot write to " << filename << "\n"; 
        return false; 
    }
    fout.imbue(locale::classic());
    fout << N << "\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            fout << setprecision(15) << mat[i * N + j] << (j == N - 1 ? "\n" : " ");
        }
    }
    return true;
}

void local_matmul(const vector<double>& local_A, const vector<double>& B,vector<double>& local_C, int N, int local_rows) {
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = local_A[i * N + k];
            for (int j = 0; j < N; ++j) {
                local_C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 4) {
        if (rank == 0) cerr << "Usage: " << argv[0] << " <inputA> <inputB> <outputC>\n";
        MPI_Finalize();
        return 1;
    }

    int N = 0;
    vector<double> A, B, C;
    
    if (rank == 0) {
        readMatrix(argv[1], N, A);
        readMatrix(argv[2], N, B);
        C.assign(N * N, 0.0);
    }
    
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    if (N == 0) {
        if (rank == 0) cerr << "Error: Failed to read matrix size\n";
        MPI_Finalize();
        return 1;
    }
    
    B.assign(N * N, 0.0);
    if (rank == 0) {
        C.assign(N * N, 0.0);
    }
    
    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    int rows_per_proc = N / size;
    int remainder = N % size;
    int local_rows = rows_per_proc + (rank < remainder ? 1 : 0);
    int offset = rank * rows_per_proc + (rank < remainder ? rank : remainder);
    
    vector<double> local_A(local_rows * N);
    vector<double> local_C(local_rows * N, 0.0);
    
    if (rank == 0) {
        for (int i = 0; i < local_rows; ++i) {
            for (int j = 0; j < N; ++j) {
                local_A[i * N + j] = A[i * N + j];
            }
        }
        int send_offset = local_rows;
        for (int p = 1; p < size; ++p) {
            int p_rows = rows_per_proc + (p < remainder ? 1 : 0);
            MPI_Send(A.data() + send_offset * N, p_rows * N, MPI_DOUBLE, p, 0, MPI_COMM_WORLD);
            send_offset += p_rows;
        }
    } else {
        MPI_Recv(local_A.data(), local_rows * N, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();
    
    local_matmul(local_A, B, local_C, N, local_rows);
    if (rank == 0) {
        for (int i = 0; i < local_rows; ++i) {
            for (int j = 0; j < N; ++j) {
                C[i * N + j] = local_C[i * N + j];
            }
        }
        int recv_offset = local_rows;
        for (int p = 1; p < size; ++p) {
            int p_rows = rows_per_proc + (p < remainder ? 1 : 0);
            MPI_Recv(C.data() + recv_offset * N, p_rows * N, MPI_DOUBLE, p, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            recv_offset += p_rows;
        }
    } else {
        MPI_Send(local_C.data(), local_rows * N, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();
    double elapsed = end_time - start_time;
    
    if (rank == 0) {
        writeMatrix(argv[3], N, C);
        
        long long flops = 2LL * N * N * N;
        double mem_mb = (3.0 * N * N * sizeof(double)) / (1024.0 * 1024.0);
        
        cout << "SIZE:" << N << "\n";
        cout << "PROCS:" << size << "\n";
        cout << "TIME:" << fixed << setprecision(6) << elapsed << "\n";
        cout << "FLOPS:" << flops << "\n";
        cout << "MEM_MB:" << fixed << setprecision(2) << mem_mb << "\n";
    }
    
    MPI_Finalize();
    return 0;
}