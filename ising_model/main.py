from vpython_view import IsingVisualizer

def main() -> None:
    ising = IsingVisualizer()
    ising.run_visualizer_ferromagnet()
    # ising.run_visualizer_paramagnet()
    # ising.run_visualizer_hysteresis()



if __name__ == "__main__":
    main()
