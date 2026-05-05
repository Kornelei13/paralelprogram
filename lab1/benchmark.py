import subprocess
import numpy as np
import matplotlib.pyplot as plt
import re
import os

SIZES = [200, 400, 800, 1200, 1600, 2000]
CPP_BIN = "./matmul"


def compile_cpp():
    print(" Compiling matmul.cpp ")
    subprocess.run(["g++", "-O3", "-std=c++17", "-march=native", "matmul.cpp", "-o", CPP_BIN], check=True)

def generate_matrix(n, fname):
    A = np.random.rand(n, n)
    with open(fname, 'w') as f:
        f.write(f"{n}\n")
        np.savetxt(f, A, fmt="%.10f", delimiter=" ")

def run_matmul(n, a_file, b_file, c_file):
    res = subprocess.run([CPP_BIN, a_file, b_file, c_file], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error running matmul for N={n}:\n{res.stderr}")
        return None
    time_val = float(re.search(r"TIME:(\d+\.\d+)", res.stdout).group(1))
    return {"time": time_val}



def plot_results(sizes, times):
    plt.style.use('seaborn-v0_8-whitegrid')
    
    plt.figure(figsize=(10, 5))
    plt.plot(sizes, times, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Размер матрицы (N)', fontsize=12)
    plt.ylabel('Время выполнения (с)', fontsize=12)
    plt.title('Зависимость времени перемножения от размера матрицы', fontsize=14)
    plt.savefig("performance_time.png", dpi=150)
    print(" Saved: performance_time.png")


def generate_markdown_table(sizes, times):
    print(" N   Время (с) ")
    for n, t, in zip(sizes, times):
        print(f" {n} , {t:.4f}  ")


def main():
    compile_cpp()
    sizes_run, times = [], []

    for n in SIZES:
        print(f"\n Эксперимент N={n}")
        a_f, b_f, c_f = f"A_{n}.txt", f"B_{n}.txt", f"C_{n}.txt"
        generate_matrix(n, a_f)
        generate_matrix(n, b_f)
        res = run_matmul(n, a_f, b_f, c_f)
        if not res: continue
        
        sizes_run.append(n)
        times.append(res["time"])
        print(f"Время: {res['time']:.4f} ")

    plot_results(sizes_run, times)
    generate_markdown_table(sizes_run, times)
    print(" Все эксперименты завершены.")

if __name__ == "__main__":
    main()