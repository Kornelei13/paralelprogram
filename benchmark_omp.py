import subprocess
import numpy as np
import matplotlib.pyplot as plt
import re
import os
import sys

SIZES = [200, 400, 800, 1200, 1600, 2000]
THREADS = [1, 2, 4, 8, 12] 
CPP_BIN = "./matmul_omp"

def get_libomp_paths():
    try:
        prefix = subprocess.run(
            ["brew", "--prefix", "libomp"],
            capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"{prefix}/include", f"{prefix}/lib"
    except:
        return "/opt/homebrew/opt/libomp/include", "/opt/homebrew/opt/libomp/lib"

def compile_cpp():
    print("Компиляция matmul_omp.cpp")
    
    inc_path, lib_path = get_libomp_paths()
    
    compile_cmd = [
        "clang++", 
        "-O3", 
        "-std=c++17",
        "-Xpreprocessor", "-fopenmp",
        f"-I{inc_path}",
        f"-L{lib_path}",
        "-lomp",
        "-Wno-unused-command-line-argument", 
        "matmul_omp.cpp", 
        "-o", CPP_BIN
    ]
    
    result = subprocess.run(compile_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f" Ошибка компиляции:\n{result.stderr}")
        sys.exit(1)
    print(" Компиляция успешна!")

def generate_matrix(n, fname):
    np.random.seed(42)  
    A = np.random.rand(n, n)
    with open(fname, 'w') as f:
        f.write(f"{n}\n")
        np.savetxt(f, A, fmt="%.10f", delimiter=" ")

def run_matmul(n, a_file, b_file, c_file, num_threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["OMP_PROC_BIND"] = "true"
    
    res = subprocess.run([CPP_BIN, a_file, b_file, c_file],capture_output=True, text=True, env=env)
    if res.returncode != 0:
        print(f" Ошибка N={n}, T={num_threads}:\n{res.stderr}")
        return None
    
    time_match = re.search(r"TIME:(\d+\.\d+)", res.stdout)
    if not time_match:
        print(f" Не удалось распарсить время из вывода:\n{res.stdout}")
        return None
        
    time_val = float(time_match.group(1))
    return {"time": time_val}

def main():
    compile_cpp()
    results = {n: {} for n in SIZES}

    for n in SIZES:
        print(f"\n Эксперимент N={n}")
        a_f, b_f, c_f = f"A_{n}.txt", f"B_{n}.txt", f"C_{n}.txt"
        generate_matrix(n, a_f)
        generate_matrix(n, b_f)

        for t in THREADS:
            print(f" Потоков: {t} ", end=" ")
            res = run_matmul(n, a_f, b_f, c_f, t)
            if res:
                results[n][t] = res["time"]
                print(f"{res['time']:.4f}с ")
            else:
                print("FAIL")

    print(" N, Потоки, Время, Ускорение, Эффективность ")
    
    plot_time, plot_speed = {n: ([], []) for n in SIZES}, {n: ([], []) for n in SIZES}

    for n in SIZES:
        t1 = results[n].get(1)
        for t in THREADS:
            if t not in results[n]: continue
            tv = results[n][t]
            sp = t1 / tv if t1 and t1 > 0 else 1.0
            ef = sp / t
            print(f" {n} , {t} , {tv:.4f} , {sp:.2f}x , {ef:.2%} ")
            plot_time[n][0].append(t); plot_time[n][1].append(tv)
            plot_speed[n][0].append(t); plot_speed[n][1].append(sp)

    plt.figure(figsize=(10, 6))
    for n in SIZES:
        tv, tm = plot_time[n]
        if tv: plt.plot(tv, tm, 'o-', label=f'N={n}')
    plt.xlabel('Потоки'); plt.ylabel('Время (с)'); plt.title('Время от числа потоков (M2 Pro)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.savefig("omp_time.png", dpi=150)
    print(" omp_time.png")

    plt.figure(figsize=(10, 6))
    for n in SIZES:
        tv, sp = plot_speed[n]
        if tv: plt.plot(tv, sp, 's-', label=f'N={n}')
    plt.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
    plt.xlabel('Потоки'); plt.ylabel('Ускорение'); plt.title('Speedup (M2 Pro)')
    plt.legend(); plt.grid(True, alpha=0.3); plt.savefig("omp_speedup.png", dpi=150)
    print(" omp_speedup.png")
    print(" Готово!")

if __name__ == "__main__":
    main()