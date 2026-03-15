import numpy as np
import matplotlib.pyplot as plt


# Physical constants (SI units)
T_INF = 20.0        # Ambient temperature (°C)
WIND_SPEED = 0.01   # Draft speed (m/s)
ALPHA = 2.1e-5      # Thermal diffusivity of air (m^2/s)
T_CPU = 90.0        # CPU source temperature (°C)

# Grid and time settings
LX = 2.0
LY = 2.0
NX = 50
NY = 50
DT = 3.0
T_FINAL = 1800.0


def run_simulation() -> None:
    dx = LX / (NX - 1)
    dy = LY / (NY - 1)
    n_steps = int(T_FINAL / DT)

    i_cpu = NX // 2
    j_cpu = NY // 2

    temperature = np.full((NY, NX), T_INF, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(
        temperature,
        cmap="jet",
        vmin=T_INF,
        vmax=T_CPU,
        origin="lower",
        extent=(0.0, LX, 0.0, LY),
    )

    plt.colorbar(image, ax=ax, label="Temperature (°C)")
    ax.set_xlabel("X-position (m)")
    ax.set_ylabel("Y-position (m)")
    ax.set_title("Initial Room State (t=0s)")

    plt.ion()
    plt.show()

    for step in range(n_steps):
        updated = temperature.copy()

        dd_ux = (temperature[1:-1, 2:] - 2 * temperature[1:-1, 1:-1] + temperature[1:-1, :-2]) / dx**2
        dd_uy = (temperature[2:, 1:-1] - 2 * temperature[1:-1, 1:-1] + temperature[:-2, 1:-1]) / dy**2
        diffusion_rate = ALPHA * (dd_ux + dd_uy)
        advection_rate = WIND_SPEED * (temperature[1:-1, 1:-1] - temperature[1:-1, :-2]) / dx

        updated[1:-1, 1:-1] = temperature[1:-1, 1:-1] + DT * (diffusion_rate - advection_rate)

        updated[j_cpu - 1 : j_cpu + 2, i_cpu - 1 : i_cpu + 2] = T_CPU
        updated[:, 0] = T_INF
        updated[:, -1] = updated[:, -2]
        updated[-1, :] = updated[-2, :]
        updated[0, :] = updated[1, :]

        temperature = updated

        if step % 10 == 0:
            image.set_array(temperature)
            ax.set_title(f"Room Cooling (t={step * DT:.2f} s). Avg T: {np.mean(temperature):.2f}°C")
            fig.canvas.draw()
            fig.canvas.flush_events()

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run_simulation()
