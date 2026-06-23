import elapy as ela


def main():
    # Step 2: Load data
    #   * {0,1}-valued matrix
    #   * pandas DataFrame object
    #   * rows are varibles
    #   * columns are observations or time points

    # load test data
    data = ela.load_testdata(1)
    print(data)


    # Step 3: Main calculation

    # Fit an Ising model to the data.
    h, W = ela.fit_exact(data)

    # Check fitting accuracy scores (1: best, 0: worst).
    acc1, acc2 = ela.calc_accuracy(h, W, data)
    print('accuracy:', acc1, acc2)

    # Calculate a basin graph.
    graph = ela.calc_basin_graph(h, W, data)

    # Calculate a disconnectivity graph.
    D = ela.calc_discon_graph(h, W, data, graph)

    # Calculate each state's frequency and transitions between states.
    freq, trans, trans2 = ela.calc_trans(data, graph)


    # Step 4: Optional calculation

    # Calculate transition matrix based on Boltzmann machine.
    P = ela.calc_trans_bm(h, W, data)

    # Calculate the depth threshold (Caution: this function is time consuming).
    n, k = data.shape
    th = ela.calc_depth_threshold(n, k)
    print('depth threshold:', th)


    # Step 5: Plot results

    # Plot on-off patterns of each local minimum.
    ela.plot_local_min(data, graph)

    # Plot the basin graph.
    ela.plot_basin_graph(graph)

    # Plot the disconnectivity graph.
    ela.plot_discon_graph(D)

    # Plot a two-dimensional landscape.
    ela.plot_landscape(D)

    # Plot each state's frequency and transitions between states.
    ela.plot_trans(freq, trans, trans2)

    # Step 6: Plot results with Plotly

    # Plot a three-dimensional landscape.
    ela.plot_landscape3d(D)

if __name__ == "__main__":
    main()
