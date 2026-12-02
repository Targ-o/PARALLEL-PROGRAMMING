#include <cuda_runtime.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err_ = (call);                                        \
        if (err_ != cudaSuccess) {                                        \
            throw runtime_error(string("CUDA error: ") +                  \
                                cudaGetErrorString(err_));                \
        }                                                                 \
    } while (0)

vector<vector<double>> readMatrix(const string& filename) {
    ifstream file(filename);

    if (!file.is_open()) {
        throw runtime_error("file can't be opened! file: " + filename);
    }

    int n;
    file >> n;

    vector<vector<double>> matrix(n, vector<double>(n));

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            file >> matrix[i][j];
        }
    }

    return matrix;
}

// Один поток CUDA вычисляет один элемент C[row][col]
__global__ void matmulKernel(const double* A, const double* B, double* C, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) {
        double sum = 0.0;
        for (int k = 0; k < n; k++) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// bx, by - размер блока потоков; kernelMs - время только ядра (мс)
vector<vector<double>> umnozenie(
    const vector<vector<double>>& A,
    const vector<vector<double>>& B,
    int bx, int by, float& kernelMs
) {
    int n = A.size();
    size_t bytes = static_cast<size_t>(n) * n * sizeof(double);

    // сплющиваем матрицы в одномерные массивы
    vector<double> hA(static_cast<size_t>(n) * n), hB(hA.size()), hC(hA.size());
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            hA[i * n + j] = A[i][j];
            hB[i * n + j] = B[i][j];
        }
    }

    double *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(bx, by);
    dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);

    cudaEvent_t e1, e2;
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));

    CUDA_CHECK(cudaEventRecord(e1));
    matmulKernel<<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaEventSynchronize(e2));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, e1, e2));

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    vector<vector<double>> C(n, vector<double>(n));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i][j] = hC[i * n + j];
        }
    }
    return C;
}

void writeMatrix(
    const string& filename,
    const vector<vector<double>>& matrix
) {
    ofstream file(filename);

    int n = matrix.size();

    file << n << "\n";

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            file << matrix[i][j];

            if (j + 1 < n) {
                file << " ";
            }
        }

        file << "\n";
    }
}

int main() {
    try {
        vector<int> sizes = {
            20, 200, 400, 800, 1200, 1600, 2000
        };

        // конфигурации блока потоков (x, y), x*y <= 1024
        vector<pair<int, int>> blocks = {
            {4, 4}, {8, 8}, {16, 16}, {32, 8}, {8, 32}, {32, 32}, {128, 1}
        };

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        cout << "GPU: " << prop.name << "\n\n";
        CUDA_CHECK(cudaFree(0));  // инициализация контекста вне замеров

        ofstream csv("results/timings.csv");
        csv << "n,block_x,block_y,grid_x,grid_y,kernel_s,total_s\n";

        for (int n : sizes) {

            string fileA = "data/matrix_a_" + to_string(n) + ".txt";
            string fileB = "data/matrix_b_" + to_string(n) + ".txt";

            auto A = readMatrix(fileA);
            auto B = readMatrix(fileB);

            if (A.size() != B.size()) {
                throw runtime_error("matrix sizes are different! canot proceed!");
            }

            cout << "Matrix size: " << n << " x " << n << "\n";
            cout << "Elements count: " << static_cast<long long>(n) * n << "\n";
            cout << "Task volume: " << static_cast<long long>(n) * n * n << "\n";

            vector<vector<double>> Cfirst;

            for (auto [bx, by] : blocks) {
                float kernelMs = 0;

                auto start = chrono::high_resolution_clock::now();

                auto C = umnozenie(A, B, bx, by, kernelMs);

                auto finish = chrono::high_resolution_clock::now();

                chrono::duration<double> total = finish - start;
                double kernelS = kernelMs / 1000.0;

                int gx = (n + bx - 1) / bx, gy = (n + by - 1) / by;

                // результат не должен зависеть от конфигурации
                if (Cfirst.empty()) Cfirst = C;
                else if (C != Cfirst)
                    throw runtime_error("results differ between configurations!");

                cout << "Block " << bx << "x" << by
                     << ", grid " << gx << "x" << gy
                     << ", kernel: " << kernelS << " s"
                     << ", total: " << total.count() << " s\n";

                csv << n << "," << bx << "," << by << "," << gx << "," << gy
                    << "," << kernelS << "," << total.count() << "\n";
            }

            string resultFile =
                "results/matrix_C_" + to_string(n) + ".txt";

            writeMatrix(resultFile, Cfirst);

            cout << "Result: " << resultFile << "\n\n";
        }

        cout << "operation: done!!\n";
    }
    catch (const exception& e) {
        cerr << "Err: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
