import time

import networkx as nx
import numpy as np
from scipy.sparse import find


def calculate_lindistflow_iterative(data, slack_index=0, slack_vm_pu=1.025, slack_va_degree=0.0):
    """
    Iterative Forward-Backward Sweep implementation of LinDistFlow.

    Args:
        data: PyTorch Geometric Data object grid info and ppci attribute.
        slack_index (int): Index of the slack bus (usually 0).
        slack_vm_pu (float): Voltage magnitude at slack bus in p.u.
        slack_va_degree (float): Voltage angle at slack bus in degrees. Transformer phase shifts (e.g. 150deg for
            the Dyn5 vector group in SimBench) are applied from the ppci branch data, not via the slack angle.

    Returns:
        np.array: Predicted Voltage Magnitudes (p.u.)
        np.array: Predicted Voltage Angles (degrees)
    """
    return calculate_distflow_iterative(data, slack_index=slack_index, slack_vm_pu=slack_vm_pu, slack_va_degree=slack_va_degree, linear=True)

# PYPOWER/pandapower ppc branch matrix column indices
F_BUS, T_BUS, BR_R, BR_X, TAP, SHIFT, BR_STATUS = 0, 1, 2, 3, 8, 9, 10

def get_branch_parameters(ppci):
    """
    Series impedance, tap ratio and phase shift of every branch, taken directly from the ppci branch matrix.

    In the PYPOWER branch model, an ideal transformer with complex ratio tap * exp(j * shift) sits at the
    from-bus end, in series with the impedance r + jx. Lines have tap = 1 and shift = 0. Parallel branches
    between the same pair of buses (e.g. the two HV/MV transformers of the SimBench MV feeders) are combined
    into one equivalent impedance.

    Note: the off-diagonal Ybus entries cannot be used for this, since for a transformer
    -1 / Ybus[f, t] = tap * exp(-j * shift) * (r + jx), i.e. the impedance is rotated by the phase shift.

    Args:
        ppci: pandapower internal pypower case (net["_ppc"]["internal"]).

    Returns:
        dict: {(f, t): (z, tap, shift_rad)} with f the from-bus of the branch.
    """
    params = {}
    for row in ppci["branch"]:
        if row[BR_STATUS].real == 0:
            continue
        f, t = int(row[F_BUS].real), int(row[T_BUS].real)
        z = complex(row[BR_R].real, row[BR_X].real)
        tap = row[TAP].real if row[TAP].real != 0 else 1.0 # PYPOWER convention: tap = 0 means ratio 1
        shift = np.deg2rad(row[SHIFT].real)

        if (t, f) in params and (f, t) not in params:
            # Parallel branch stored in the opposite orientation. Only unambiguous for lines.
            assert np.isclose(tap, 1.0) and np.isclose(shift, 0.0) and np.isclose(params[(t, f)][1], 1.0) \
                and np.isclose(params[(t, f)][2], 0.0), "Reversed parallel transformers are not supported."
            f, t = t, f
        if (f, t) in params:
            z_other, tap_other, shift_other = params[(f, t)]
            assert np.isclose(tap, tap_other) and np.isclose(shift, shift_other), \
                "Parallel branches with different tap ratio or phase shift are not supported."
            z = 1.0 / (1.0 / z_other + 1.0 / z)
        params[(f, t)] = (z, tap, shift)
    return params

def calculate_distflow_iterative(data, slack_index=0, slack_vm_pu=1.025, slack_va_degree=0.0, linear=False):
    """
    Iterative Forward-Backward Sweep implementation of DistFlow.
    https://doi.org/10.1109/61.25627.

    Meshed networks are treated radially: power flows are assigned along the shortest-hop (BFS) spanning tree
    rooted at the slack bus, and branches outside this tree carry no flow.

    Args:
        data: PyTorch Geometric Data object grid info and ppci attribute.
        slack_index (int): Index of the slack bus (usually 0).
        slack_vm_pu (float): Voltage magnitude at slack bus in p.u.
        slack_va_degree (float): Voltage angle at slack bus in degrees. Transformer phase shifts (e.g. 150deg for
            the Dyn5 vector group in SimBench) are applied from the ppci branch data, not via the slack angle.
        linear (bool): Whether to use linearized DistFlow equations.

    Returns:
        np.array: Predicted Voltage Magnitudes (p.u.)
        np.array: Predicted Voltage Angles (degrees)
    """
    # 1. Extract Data from Source
    # ppci Sbus is Net Injection. We need Net Load.
    # This handles both P (Real) and Q (Imag) simultaneously.
    Sbus = -1 * data.ppci["Sbus"].copy()
    num_nodes = Sbus.shape[0]
    P_load = Sbus.real
    Q_load = Sbus.imag

    # Pandapower adds extra buses for pypower modeling. Luckily, based on how pandapower does it, when we only have
    # slack and PQ nodes, we know the first N would be the predictions for the buses we are interested in.
    assert all((data.x[1:, 0] - P_load[1:len(data.x)]) < 1e-6)
    assert all((data.x[1:, 1] - Q_load[1:len(data.x)]) < 1e-6)

    # 2. Pre-processing Topology
    # Branch parameters (impedance, tap ratio, phase shift) from the ppci branch matrix
    branch_params = get_branch_parameters(data.ppci)
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(branch_params.keys())

    def get_edge(parent, node):
        """Returns (r, x, tap, shift_rad, parent_is_from_bus) for the branch connecting parent -> node."""
        if (parent, node) in branch_params:
            z, tap, shift = branch_params[(parent, node)]
            return z.real, z.imag, tap, shift, True
        z, tap, shift = branch_params[(node, parent)]
        return z.real, z.imag, tap, shift, False

    # 3. Build Path Matrix (BFS Tree)
    # Shortest-hop paths from the slack define a radial spanning tree (meshed branches outside it are ignored)
    paths = nx.shortest_path(G, source=slack_index)

    # 4. Backward Sweep (Summing Power)
    # Sort by distance to slack (leaves last)
    sorted_nodes = sorted(paths.keys(), key=lambda n: len(paths[n]))
    P_flow = P_load.copy()
    Q_flow = Q_load.copy()

    # Map each node to its parent for fast lookup
    # paths[node] = [slack, ..., parent, node]
    parents = {}
    for node in paths:
        if node != slack_index:
            # Node is at last index (-1), so parent is -2.
            parents[node] = paths[node][-2]

    # Iterate from leaves up to slack
    for node in sorted_nodes[::-1]:
        if node == slack_index:
            continue

        parent = parents[node]
        # Accumulate this node's total required power into the parent
        P_node = P_flow[node]
        Q_node = Q_flow[node]

        if not linear:
            r, x, _, _, _ = get_edge(parent, node)
            # Here, we usually need to divide this value by v^2, but this is unknown.
            # Like in the original paper, we assume v^2 ≈ 1 p.u.
            P_loss_line = (P_node**2 + Q_node**2)
            P_node += (r*P_loss_line)
            Q_node += (x*P_loss_line)

        P_flow[parent] += P_node
        Q_flow[parent] += Q_node

    # 5. Forward Sweep (Calculating Voltage)
    # Initialize voltages with slack voltage
    V_sq = np.zeros(num_nodes)
    V_sq[:] = slack_vm_pu**2 # Set all to slack initially (will be overwritten)

    Va_rad = np.zeros(num_nodes)
    Va_rad[:] = np.deg2rad(slack_va_degree)

    # Iterate from slack down to leaves
    for node in sorted_nodes:
        if node == slack_index:
            continue

        parent = parents[node]
        r, x, tap, shift, parent_is_from = get_edge(parent, node)

        # The flow on the line connecting parent -> node
        # is exactly the accumulated flow we calculated for 'node'
        p_line = P_flow[node]
        q_line = Q_flow[node]

        # The ideal transformer (tap ratio and phase shift) sits at the from-bus end of the branch,
        # in series with r + jx. For lines tap = 1 and shift = 0, so this reduces to the standard update.
        if parent_is_from:
            # Parent -> ideal transformer -> impedance -> node
            v_sq_send = V_sq[parent] / tap**2
            va_send = Va_rad[parent] - shift
        else:
            # Parent -> impedance -> ideal transformer -> node
            v_sq_send = V_sq[parent]
            va_send = Va_rad[parent]

        # LinDistFlow equation: V_recv^2 = V_send^2 - 2(rP + xQ)
        # Positive Load (P_line) causes Voltage Drop (Subtraction)
        v_sq_recv = v_sq_send - 2 * (r * p_line + x * q_line)
        # Angle Drop = (X * P - R * Q) / V_send^2
        va_recv = va_send - ((x * p_line - r * q_line) / v_sq_send)

        if not linear:
            # DistFlow equation: V_recv^2 = V_send^2 - 2(rP + xQ) + (r^2 + x^2)(P^2 + Q^2)/(V_send^2)
            v_sq_recv += ((r**2 + x**2)*(p_line**2 + q_line**2)/v_sq_send)

        if parent_is_from:
            V_sq[node] = v_sq_recv
            Va_rad[node] = va_recv
        else:
            V_sq[node] = v_sq_recv * tap**2
            Va_rad[node] = va_recv + shift

    # Return the same length as the original data
    return np.sqrt(np.maximum(V_sq, 0))[:len(data.x)], np.rad2deg(Va_rad[:len(data.x)])

def verify_lindistflow_calculation(data, true_voltages, slack_index=0, slack_vm_pu=1.025):
    """
    Debugs the LinDistFlow calculation by inspecting the worst prediction.
    """
    # 1. Check the standard iterative approach
    start = time.time()
    pred_voltages_iter, _ = calculate_lindistflow_iterative(data, slack_index, slack_vm_pu)
    end = time.time()
    rmse = lambda x,y: np.sqrt(np.mean((x - y)**2))
    print("\n--- VERIFYING IMPLEMENTATIONS MATCH ---")
    print(f"Pred rmse iter:   {rmse(pred_voltages_iter, true_voltages):.4f} p.u.")

    pred_speed_iter = (end-start)
    print("\n--- COMPARING IMPLEMENTATION SPEEDS ---")
    print(f"Pred speed(s) iter:   {pred_speed_iter:.4f}s.")
    
    # 2. Find the node with the biggest mismatch
    # (Skip slack index 0)
    diff = pred_voltages_iter - true_voltages
    worst_node = np.argmax(np.abs(diff)[1:]) + 1 # +1 because we skipped index 0
    
    print(f"\n--- DEBUGGING NODE {worst_node} (Worst Node) ---")
    print(f"Pred: {pred_voltages_iter[worst_node]:.4f} p.u.")
    print(f"True: {true_voltages[worst_node]:.4f} p.u.")
    print(f"Slack V: {data.ppci['bus'][slack_index, 7]:.4f} p.u.")
