import subprocess
import numpy as np
import matplotlib.pyplot as plt
import re
import os
import sys

SIZES = [200, 400, 800, 1200, 1600, 2000]
PROCS_LIST = [1, 2, 4, 8, 12]
CPP_BIN = "./matmul_mpi"

def compile_cpp():
    """Компиляция с mpicxx """
    print(" Компиляция matmul_mpi.cpp ")
    
    try:
        subprocess.run(["mpicxx", "--version"], capture_output=True, check=True)
    except FileNotFoundError:
        sys.exit(1)
    
    compile_cmd = [
        "mpicxx", 
        "-O3", 
        "-std=c++17",
        "-mcpu=native", 
        "matmul_mpi.cpp", 
        "-o", CPP_BIN
    ]
    
    result = subprocess.run(compile_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f" Ошибка компиляции:\n{result.stderr}")
        sys.exit(1)
    print(" Компиляция успешна!")

def generate_matrix(n, fname):
    """Генерация случайной матрицы"""
    np.random.seed(42)
    A = np.random.rand(n, n)
    with open(fname, 'w') as f:
        f.write(f"{n}\n")
        np.savetxt(f, A, fmt="%.10f", delimiter=" ")

def run_matmul_mpi(n, a_file, b_file, c_file, num_procs):
    """Запуск MPI-программы с указанным числом процессов"""
    cmd = ["mpirun", "-np", str(num_procs), CPP_BIN, a_file, b_file, c_file]
    
    if sys.platform == 'darwin':
        cmd.insert(1, "--allow-run-as-root")
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f" Ошибка N={n}, P={num_procs}:\n{res.stderr}")
        return None
    
    time_match = re.search(r"TIME:(\d+\.\d+)", res.stdout)
    if not time_match:
        print(f" Не удалось распарсить время: {res.stdout}")
        return None
    
    return {"time": float(time_match.group(1))}

def main():
    compile_cpp()
    results = {n: {} for n in SIZES}
    
    print(f"\n Запуск экспериментов на {sys.platform.upper()}")
    
    for n in SIZES:
        print(f"\nЭксперимент N={n}")
        a_f, b_f, c_f = f"A_{n}.txt", f"B_{n}.txt", f"C_{n}.txt"
        
        generate_matrix(n, a_f)
        generate_matrix(n, b_f)
        
        for p in PROCS_LIST:
            print(f"   Процессы: {p}", end=" ")
            res = run_matmul_mpi(n, a_f, b_f, c_f, p)
            if res:
                results[n][p] = res["time"]
                print(f"{res['time']:.4f}с ")
            else:
                print("FAIL")



    print("N, Процессы, Время, Ускорение, Эффективность")
    
    plot_time = {n: ([], []) for n in SIZES}
    plot_speed = {n: ([], []) for n in SIZES}
    
    for n in SIZES:
        t1 = results[n].get(1)
        for p in PROCS_LIST:
            if p not in results[n]: continue
            tv = results[n][p]
            speedup = t1 / tv if t1 and t1 > 0 else 1.0
            efficiency = speedup / p
            
            print(f"{n}, {p}, {tv:.4f}, {speedup:.2f}x, {efficiency:.2%}")
            
            plot_time[n][0].append(p)
            plot_time[n][1].append(tv)
            plot_speed[n][0].append(p)
            plot_speed[n][1].append(speedup)
    
    plt.figure(figsize=(10, 6))
    for n in SIZES:
        pv, tm = plot_time[n]
        if pv:
            plt.plot(pv, tm, 'o-', label=f'N={n}', linewidth=2)
    plt.xlabel('Количество процессов (MPI)', fontsize=12)
    plt.ylabel('Время выполнения (с)', fontsize=12)
    plt.title('MPI: Время от числа процессов', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig("mpi_time_vs_procs.png", dpi=150, bbox_inches='tight')
    print(" Сохранён: mpi_time_vs_procs.png")
    
    plt.figure(figsize=(10, 6))
    for n in SIZES:
        pv, sp = plot_speed[n]
        if pv:
            plt.plot(pv, sp, 's-', label=f'N={n}', linewidth=2)
    plt.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
    plt.plot(PROCS_LIST, PROCS_LIST, 'k--', label='Линейное ускорение', alpha=0.3)
    plt.xlabel('Количество процессов', fontsize=12)
    plt.ylabel('Ускорение', fontsize=12)
    plt.title('MPI: Масштабируемость', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig("mpi_speedup.png", dpi=150, bbox_inches='tight')
    print(" Сохранён: mpi_speedup.png")
    
    print("\n Готово!")

if __name__ == "__main__":
    main()