#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <cctype>
#include <string>
#include <omp.h>

constexpr int NODES = 4500;
constexpr double DAMPING = 0.85;
constexpr double EPSILON = 1e-9;
constexpr int MAX_ITER = 1000;

int adjacency[NODES][NODES];
int out_degree[NODES];
double rank_serial[NODES];
double rank_parallel[NODES];
double new_rank[NODES];

void init_graph_large() {
    std::srand(42);
    for (int i = 0; i < NODES; i++) {
        out_degree[i] = 0;
        for (int j = 0; j < NODES; j++) {
            if (i != j && (std::rand() % 1000 < 10)) {
                adjacency[i][j] = 1;
                out_degree[i]++;
            } else {
                adjacency[i][j] = 0;
            }
        }
        if (out_degree[i] == 0) {
            int r = std::rand() % NODES;
            adjacency[i][r] = 1;
            out_degree[i] = 1;
        }
    }
}

void pagerank_serial() {
    for (int i = 0; i < NODES; i++)
        rank_serial[i] = 1.0 / NODES;

    for (int iter = 0; iter < MAX_ITER; iter++) {
        double diff = 0.0;
        for (int i = 0; i < NODES; i++) {
            new_rank[i] = (1.0 - DAMPING) / NODES;
            for (int j = 0; j < NODES; j++) {
                if (adjacency[j][i] && out_degree[j] > 0) {
                    new_rank[i] += DAMPING * rank_serial[j] / out_degree[j];
                }
            }
            diff += std::fabs(new_rank[i] - rank_serial[i]);
        }
        for (int i = 0; i < NODES; i++)
            rank_serial[i] = new_rank[i];

        if (diff < EPSILON)
            break;
    }
}

void pagerank_parallel(int num_threads) {
    omp_set_num_threads(num_threads);

    for (int i = 0; i < NODES; i++)
        rank_parallel[i] = 1.0 / NODES;

    for (int iter = 0; iter < MAX_ITER; iter++) {
        double diff = 0.0;

        #pragma omp parallel for reduction(+:diff) schedule(static)
        for (int i = 0; i < NODES; i++) {
            new_rank[i] = (1.0 - DAMPING) / NODES;

            for (int j = 0; j < NODES; j++) {
                if (adjacency[j][i] && out_degree[j] > 0) {
                    new_rank[i] += DAMPING * rank_parallel[j] / out_degree[j];
                }
            }

            diff += std::fabs(new_rank[i] - rank_parallel[i]);
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < NODES; i++)
            rank_parallel[i] = new_rank[i];

        if (diff < EPSILON)
            break;
    }
}

bool is_number(const std::string& str) {
    if (str.empty()) return false;
    size_t start = 0;
    if (str[0] == '+' || str[0] == '-') start = 1;
    if (start >= str.length() || !std::isdigit(str[start])) return false;
    for (size_t i = start; i < str.length(); ++i) {
        if (!std::isdigit(str[i])) return false;
    }
    return true;
}

int get_safe_int(const std::string& message) {
    std::string input;
    int number;
    while (true) {
        std::cout << message;
        std::getline(std::cin, input);
        if (!is_number(input)) {
            std::cout << "Please just enter a Number not Word or Symbol! \n\n";
            continue;
        }
        number = std::stoi(input);
        return number;
    }
}

int main() {
    double start, end;
    double serial_time, parallel_time;
    int num_threads;

    init_graph_large();

    std::cout << "SERIAL executing...\n";
    start = omp_get_wtime();
    pagerank_serial();
    end = omp_get_wtime();
    serial_time = end - start;
    std::cout << "SERIAL execution time:   " << std::fixed << std::setprecision(6) << serial_time << " seconds\n";

    num_threads = get_safe_int("How many Thread do you want to use? ");

    std::cout << "PARALLEL executing...\n";
    start = omp_get_wtime();
    pagerank_parallel(num_threads);
    end = omp_get_wtime();
    parallel_time = end - start;
    std::cout << "PARALLEL execution time: " << std::fixed << std::setprecision(6) << parallel_time 
              << " seconds (with " << num_threads << " threads)\n";

    double speedup = serial_time / parallel_time;
    std::cout << "\n--- PERFORMANCE METRICS ---\n";
    std::cout << "Serial Time   : " << std::fixed << std::setprecision(6) << serial_time << " s\n";
    std::cout << "Parallel Time : " << std::fixed << std::setprecision(6) << parallel_time << " s\n";
    std::cout << "Speedup       : " << std::fixed << std::setprecision(2) << speedup << "x\n";

    double total_error = 0.0;
    for (int i = 0; i < NODES; i++) {
        total_error += std::fabs(rank_serial[i] - rank_parallel[i]);
    }
    std::cout << "Error between serial and parallel: " << std::fixed << std::setprecision(12) << total_error << "\n";

    std::cout << "\n--- FINAL PAGE RANK VALUES (SERIAL) ---\n";
    for (int i = 0; i < 20; i++) {
        std::cout << "Node " << i << ": " << std::fixed << std::setprecision(12) << rank_serial[i] << "\n";
    }

    std::cout << "\n--- FINAL PAGE RANK VALUES (PARALLEL) ---\n";
    for (int i = 0; i < 20; i++) {
        std::cout << "Node " << i << ": " << std::fixed << std::setprecision(12) << rank_parallel[i] << "\n";
    }

    std::cout << "\nIf you want to exit just click Enter...";
    std::cin.get();
    std::cin.get();

    return 0;
}

