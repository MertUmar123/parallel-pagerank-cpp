# Parallel PageRank Implementation in C++ (OpenMP)


This project implements the PageRank algorithm in C++ using both serial and parallel (OpenMP) approaches. 

The goal is to compare performance between single-threaded and multi-threaded execution, measure speedup, and analyze computational efficiency on large graphs.

Key features:
- Random graph generation (4500 nodes)
- Serial PageRank implementation
- Parallel PageRank using OpenMP
- Performance benchmarking (execution time, speedup)
- Error comparison between implementations

## How to Run

```bash
g++ -fopenmp pagerank.cpp -o pagerank
./pagerank
