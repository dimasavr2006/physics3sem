import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# --- ФУНКЦИИ СВОЙСТВ МАТЕРИАЛА ---
def conductivity(x):  # проводимость sigma(x)
    return 1 + x


def dielectric(x):  # диэлектрическая проницаемость eps(x)
    return 1.771e-11 * (1 + 0.5 * x)


def voltage(t):  # включение напряжения
    if t < 0:
        raise ValueError("Время - неотрицательно")
    elif t == 0:
        return 0
    else:
        return 10.0


def tau(x):
    return dielectric(x) / conductivity(x)


# --- ВВОД ПАРАМЕТРОВ ---
def set_num_of_parts_length():
    val = input("Введите частоту дискретизации для расстояния (по умолчанию 100): ")
    return int(val) if val else 100


def set_num_of_parts_time():
    val = input("Введите частоту дискретизации для времени (по умолчанию 3000): ")
    return int(val) if val else 3000


# --- КОНСТАНТЫ ---
L = 1.0
TAU_0 = tau(0)
T = 10 * TAU_0

NUM_OF_PARTS_L = set_num_of_parts_length()
NUM_OF_PARTS_T = set_num_of_parts_time()

# шаги сетки
D_L = L / (NUM_OF_PARTS_L - 1)
D_T = T / (NUM_OF_PARTS_T - 1)


# --- ОСНОВНЫЕ РАСЧЕТНЫЕ ФУНКЦИИ ---

def ef(rho_row, eps_values, u):
    q_cum = np.cumsum(rho_row) * D_L

    int_inv_eps = np.sum(1.0 / eps_values) * D_L
    int_q_div_eps = np.sum(q_cum / eps_values) * D_L

    d0 = (u - int_q_div_eps) / int_inv_eps

    d_field = d0 + q_cum
    e_field = d_field / eps_values

    return e_field


def rho_part(rho_hist, e_hist, i_hist, time_array, length_array, eps_values, sigma_values):
    for n in range(NUM_OF_PARTS_T - 1):
        t = time_array[n]
        u = voltage(t)

        e_hist[n, :] = ef(rho_hist[n, :], eps_values, u)

        j_cond = sigma_values * e_hist[n, :]
        i_hist[n] = np.mean(j_cond)  # Средний ток в цепи

        d_j_dx = np.gradient(j_cond, D_L, edge_order=2)

        d_rho_dt = -d_j_dx
        rho_hist[n + 1, :] = rho_hist[n, :] + d_rho_dt * D_T

    e_hist[-1, :] = ef(rho_hist[-1, :], eps_values, voltage(T))
    i_hist[-1] = np.mean(sigma_values * e_hist[-1, :])

    return rho_hist, e_hist, i_hist


def create_animation(length_array, time_array, rho_hist):
    fig, ax = plt.subplots()
    ax.set_xlabel("Координата x, м")
    ax.set_ylabel("Плотность заряда p, Кл/м³")
    ax.set_title("Динамика распределения объёмного заряда p(x,t)")
    ax.grid(True)

    ax.set_xlim(0, L)

    min_rho, max_rho = np.min(rho_hist), np.max(rho_hist)
    if min_rho == max_rho:
        ax.set_ylim(min_rho - 1e-12, max_rho + 1e-12)
    else:
        margin = (max_rho - min_rho) * 0.1
        ax.set_ylim(min_rho - margin, max_rho + margin)

    line, = ax.plot([], [], lw=2)
    time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

    def init():
        line.set_data([], [])
        time_text.set_text('')
        return line, time_text

    def update(frame):
        line.set_data(length_array, rho_hist[frame, :])
        time_text.set_text(f't = {time_array[frame]:.2e} c')
        return line, time_text

    step = max(1, NUM_OF_PARTS_T // 150)
    frames = range(0, NUM_OF_PARTS_T, step)

    ani = FuncAnimation(fig, update, frames=frames,
                        init_func=init, blit=True)

    try:
        ani.save('charge_dynamics.gif', writer='pillow', fps=30)
        ani.save('charge_dynamics.mp4', writer='ffmpeg', fps=30)
    except Exception as e:
        print(f"Ошибка сохранения: {e}")
        plt.show()

    plt.close(fig)


def find_settling_time(rho_hist, time_array, threshold=0.01):  # 1% точность
    final_rho = rho_hist[-1, :]
    diffs = np.sqrt(np.mean((rho_hist - final_rho) ** 2, axis=1))
    max_diff = np.max(diffs)

    if max_diff == 0:
        print("Изменений не обнаружено.")
        return

    try:
        settling_indices = np.where(diffs < threshold * max_diff)[0]
        if len(settling_indices) > 0:
            settling_time = time_array[settling_indices[0]]
            print(f"Время установления (до {threshold * 100}% от постоянного состояния): {settling_time:.2e} с")
            return settling_time
        else:
            print("Система не достигла стационарного состояния за заданное время.")
    except Exception as e:
        print(f"Ошибка при поиске времени: {e}")


def plot_total_charge(rho_hist, time_array):
    total_charge = np.sum(rho_hist, axis=1) * D_L
    plt.figure()
    plt.plot(time_array, total_charge)
    plt.title("Зависимость полного заряда Q от времени t")
    plt.xlabel("Время t, с")
    plt.ylabel("Полный заряд Q, Кл/м^2")
    plt.grid(True)
    plt.show()
    return total_charge


# --- MAIN ---

def main():
    time_array = np.linspace(0, T, NUM_OF_PARTS_T)
    length_array = np.linspace(0, L, NUM_OF_PARTS_L)

    e_hist = np.zeros((NUM_OF_PARTS_T, NUM_OF_PARTS_L))
    rho_hist = np.zeros((NUM_OF_PARTS_T, NUM_OF_PARTS_L))
    i_hist = np.zeros(NUM_OF_PARTS_T)

    eps_values = dielectric(length_array)
    sigma_values = conductivity(length_array)

    rho_hist, e_hist, i_hist = rho_part(
        rho_hist,
        e_hist,
        i_hist,
        time_array,
        length_array,
        eps_values,
        sigma_values
    )

    create_animation(length_array, time_array, rho_hist)
    find_settling_time(rho_hist, time_array)
    plot_total_charge(rho_hist, time_array)


if __name__ == "__main__":
    main()