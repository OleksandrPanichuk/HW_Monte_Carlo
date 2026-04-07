import numpy as np
import time
import csv
import os


def estimate_pi(n):
    start_time = time.perf_counter()

    batch_size = 10_000_000
    inside_circle = 0

    for i in range(0, n, batch_size):
        current_batch = min(batch_size, n - i)
        x = np.random.random(current_batch)
        y = np.random.random(current_batch)
        inside_circle += np.sum(x ** 2 + y ** 2 <= 1.0)

    pi_est = 4 * inside_circle / n
    exec_time = time.perf_counter() - start_time
    return pi_est, exec_time


n_values = [10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9, 10 ** 10, 10 ** 11]
results_dir = 'results'
os.makedirs(results_dir, exist_ok=True)
file_path = os.path.join(results_dir, 'pi_monte_carlo_results.csv')

with open(file_path, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['N', 'pi_estimated', 'accuracy', 'execution_time', 'time_per_point'])

    for n in n_values:
        pi_est, exec_time = estimate_pi(n)
        accuracy = abs(pi_est - np.pi)
        tpp = exec_time / n
        writer.writerow([n, pi_est, accuracy, exec_time, tpp])
        print(f"Done N={n}: pi={pi_est:.6f}, time={exec_time:.2f}s")