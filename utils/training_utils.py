import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import simbench as sb
from tqdm import tqdm

import time
import os

from utils.physics_informed_loss_optimized import create_batch_physics_loss

def create_log_dir():
    """
    Create a logging directory for the current run.
    The directory structure is: out/<timestamp>/
        
    Returns:
        str: Path to the created logging directory.
    """
    log_dir = os.path.join('out', time.strftime('%Y-%m-%d_%H-%M-%S'))
    os.makedirs(log_dir, exist_ok=True)
    return log_dir

def get_model_save_path(log_dir, model_id='0'):
    """
    Generate a file path for saving model weights.
    The file is named 'model_weights_<model_id>.pt' and is located in the logging directory.
    Args:
        log_dir (str): Path to the logging directory.
        model_id (str, optional): Identifier for the model version. Defaults to '0'.
    Returns:
        str: Full path to the model weights file.
    """
    return os.path.join(log_dir, f'model_weights_{model_id}')

def setup_seeds(seed=12):
    """
    Set random seeds for reproducibility.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    return

def get_device():
    """
    Get the device to be used for PyTorch operations.
    
    Returns:
        torch.device: The device (CPU or GPU) to be used.
    """
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        # else "mps"
        # if torch.backends.mps.is_available()
        else "cpu"
    )
    return device

def get_dist_grid_codes(scenario=1):
    """
    Get distribution grid codes for a specific scenario.
    Args:
        scenario (int, optional): Scenario number for Simbench. Defaults to 1.
    Returns:
        list: Sorted list of distribution grid codes.
    """
    # Create the codes for the distribution grid cases of Simbench (LV and MV and any combination of the two)
    codes = sb.collect_all_simbench_codes(scenario=scenario)
    dist_grid_codes = list(filter(lambda x: "no_sw" in x and ("-MV-" in x or "-LV-" in x), codes))
    return sorted(dist_grid_codes)

def plot_loss(log_dir,
              model_classname,
              train_loss_vec,
              val_loss_vec,
              fig_id='0'):
    """
    Plot training and validation loss curves and save the figure.
    Args:
        log_dir (str): Directory to save the plot.
        model_classname (str): Name of the model class (for title).
        train_loss_vec (list or np.array): Training loss values over epochs.
        val_loss_vec (list or np.array): Validation loss values over epochs.
        fig_id (str, optional): Identifier for the figure file. Defaults to '0'.
    """
    filename = os.path.join(log_dir, f'fig_{fig_id}.png')
    _, ax = plt.subplots()
    start = (len(train_loss_vec) // 5)*4 # Plot only last 20% of epochs
    ax.plot(train_loss_vec[start:], label = 'train loss')
    ax.plot(val_loss_vec[start:], label = 'val loss')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()
    title = f"{model_classname}"
    ax.set_title(title)
    plt.savefig(filename)
    print(f'Figure saved to: {filename}')

def normalized_mse_loss(pred, target, eps=1e-8):
    """
    Compute the normalized mean squared error loss.
    Args:
        pred (torch.Tensor): Predicted values of shape (N, D).
        target (torch.Tensor): True values of shape (N, D).
        eps (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.
    Returns:
        torch.Tensor: The computed normalized MSE loss (scalar).
    """
    # To give equal importance to smaller and larger features, we weigh the loss
    # by the inverse of the true vector’s norm.

    # Compute the L2 norm across the dimensions of the true vectors
    target_norm = torch.norm(target, dim=0, keepdim=True) + eps  # Shape: (1, D)
    weights = 1.0 / target_norm  # Shape: (1, D)
    # Compute the element-wise MSE
    mse = nn.functional.mse_loss(pred, target, reduction='none')  # Shape: (N, D)
    # Apply weights and compute the mean
    weighted_mse = weights * mse  # Broadcasting over (N, D)
    # Return the mean loss across all elements
    return weighted_mse.mean()

def complex_mse_loss(y_pred, y_true):
    """
    Compute mean squared error loss for complex-valued predictions.
    Args:
        y_pred (torch.Tensor): Predicted complex values.
        y_true (torch.Tensor): True complex values.

    Returns:
        torch.Tensor: The computed mean squared error loss.
    """
    # Calculate the difference between predictions and true values
    diff = y_pred - y_true

    # Calculate the squared magnitude: |z|^2 = real^2 + imag^2
    squared_magnitude = diff.real ** 2 + diff.imag ** 2

    # Return the mean over all elements
    return torch.mean(squared_magnitude)

def normalized_mae_loss(pred, target, eps=1e-8):
    """
    Compute the normalized mean absolute error loss.
    Args:
        pred (torch.Tensor): Predicted values of shape (N, D).
        target (torch.Tensor): True values of shape (N, D).
        eps (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.
    Returns:
        torch.Tensor: The computed normalized MAE loss (scalar).
    """
    # To give equal importance to smaller and larger features, we weigh the loss
    # by the inverse of the true vector’s norm.

    # Compute the L2 norm across the dimensions of the true vectors
    target_norm = torch.norm(target, dim=0, keepdim=True) + eps  # Shape: (1, D)
    weights = 1.0 / target_norm  # Shape: (1, D)
    # Compute the element-wise MAE
    mae = nn.functional.l1_loss(pred, target, reduction='none')  # Shape: (N, D)
    # Apply weights and compute the mean
    weighted_mae = weights * mae  # Broadcasting over (N, D)
    # Return the mean loss across all elements
    return weighted_mae.mean()

def complex_mae_loss(y_pred, y_true):
    """
    Compute mean absolute error loss for complex-valued predictions.
    Args:
        y_pred (torch.Tensor): Predicted complex values.
        y_true (torch.Tensor): True complex values.

    Returns:
        torch.Tensor: The computed mean absolute error loss.
    """
    # torch.abs computes the complex magnitude: sqrt(real^2 + imag^2)
    return torch.mean(torch.abs(y_pred - y_true))

def train(model,
          device,
          loader_train,
          loader_val,
          epochs=100,
          physics_epochs=0,
          lambda_physics=1e-8,
          learning_rate=1e-3,
          early_stopping=True,
          patience=100,
          best_val_weights=True,
          save_model_to='',
          log_epochs=False):
    """
    Train a PyTorch model with early stopping and optional best weights saving.
    Args:
        model (torch.nn.Module): The PyTorch model to be trained.
        device (torch.device): The device to run the training on (CPU or GPU).
        loader_train (torch.utils.data.DataLoader): DataLoader for the training dataset.
        loader_val (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        epochs (int, optional): Maximum number of training epochs. Defaults to 100.
        physics_epochs (int, optional): Number of additional epochs to fine-tune with physics loss if model.use_physics_loss() is True. Defaults to 0.
        lambda_physics (float, optional): Weight for the physics loss term. Defaults to 1e-8.
        learning_rate (float, optional): Learning rate for the optimizer. Defaults to 1e-3.
        early_stopping (bool, optional): Whether to use early stopping. Defaults to True.
        patience (int, optional): Number of epochs to wait for improvement before stopping. Defaults to 100.
        best_val_weights (bool, optional): Whether to save the best model weights. Defaults to True.
        save_model_to (str, optional): Path to save the final model weights. If empty, model is not saved. Defaults to ''.
        log_epochs (bool, optional): Whether to log loss every 100 epochs. Defaults to False.
    Returns:
        tuple: (train_loss_vec, val_loss_vec, best_val_loss, corresponding_train_loss, total_epochs, train_time)
            - train_loss_vec (np.array): Training loss values over epochs.
            - val_loss_vec (np.array): Validation loss values over epochs.
            - best_val_loss (float): Best validation loss achieved.
            - corresponding_train_loss (float): Training loss corresponding to the best validation loss.
            - total_epochs (int): Total number of epochs run (may be less than max epochs due to early stopping).
            - train_time (float): Total training time in seconds.
    """
    # Configure hyperparameters
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Add learning rate scheduler for physics-informed training
    # Start high to escape poor local minima, then reduce for fine-tuning
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=200, min_lr=0.00001
    )
    
    loss_fn = normalized_mse_loss
    val_loss_fn = normalized_mae_loss
    
    # Standard MSE loss (not normalized)
    # loss_fn = nn.MSELoss(reduction='mean') # Average over all elements

    # Variables to track best model
    best_val_loss = np.Inf
    best_weights = model.state_dict() # Could be random weights to start
    corresponding_train_loss = np.Inf
    wait = 0

    # Setup arrays to track training performance
    train_loss_vec = np.empty(epochs)
    train_loss_vec[:] = np.nan 
    val_loss_vec = np.empty(epochs)
    val_loss_vec[:] = np.nan

    # Run timed train-eval loop
    start = time.time()
    total_epochs = 0

    assert model.is_supervised() or model.use_physics_loss() or model.is_analytical(), (
        "Model must be supervised, use physics loss, or be analytical."
    )

    if model.is_analytical():
        # Does not need to be trained
        return train_loss_vec, val_loss_vec, best_val_loss, corresponding_train_loss, total_epochs, 0.0

    if model.is_complex():
        loss_fn = complex_mse_loss # Use MSE loss for complex models. Only one output (complex voltage).
        val_loss_fn = complex_mae_loss

    if model.use_physics_loss():
        physics_loss_fn = create_batch_physics_loss(device=device, is_complex=model.is_complex(), grid_loss_reduction='mean') # Create physics loss function for batches
        if not model.use_weighted_loss():
            # Reduce the number of epochs for the first phase of training if we are going to fine-tune with physics loss later.
            epochs -= physics_epochs

    if model.is_supervised():
        best_training_epoch = 0
        for epoch in tqdm(range(epochs)):
            # Train
            model.train()
            loss_train = 0

            for batch_train in loader_train:
                optimizer.zero_grad()
                batch_train = batch_train.to(device)
                pred = model(batch_train)
                hops_to_slack = batch_train.x.shape[-1] - 1
                pq_mask = (batch_train.x[:, hops_to_slack] != 0)
                loss = loss_fn(pred[pq_mask], batch_train.y[pq_mask])
                if model.use_physics_loss() and model.use_weighted_loss():
                    # Separate the batch into individual graphs for physics loss calculation
                    # We use boolean mask (batch_train.batch == i) to select the rows, i.e. nodes, of pred that belong to graph i.
                    batch_predictions = [pred[(batch_train.batch == i)] for i in range(batch_train.num_graphs)]
                    physics_loss, _ = physics_loss_fn(batch_predictions, batch_train.to_data_list())
                    loss += lambda_physics * physics_loss
                loss.backward()
                optimizer.step()
                loss_train += loss.item()*batch_train.num_graphs
            loss_train /= len(loader_train.dataset)

            # Validate
            model.eval()
            loss_val = 0

            # Disable gradient tracking during validation for efficiency
            with torch.no_grad():
                for batch_val in loader_val:
                    batch_val = batch_val.to(device)
                    pred = model(batch_val)
                    hops_to_slack = batch_val.x.shape[-1] - 1
                    pq_mask = (batch_val.x[:, hops_to_slack] != 0)
                    loss = val_loss_fn(pred[pq_mask], batch_val.y[pq_mask])
                    loss_val += loss.item()*batch_val.num_graphs
            loss_val /= len(loader_val.dataset)

            # Early stopping and update of best model
            if early_stopping or best_val_weights:
                if loss_val < best_val_loss:
                    wait = 0
                    best_weights = model.state_dict()
                    best_val_loss = loss_val
                    corresponding_train_loss = loss_train
                    best_training_epoch = epoch + 1
                elif wait >= patience and early_stopping:
                    total_epochs = epoch + 1
                    break
                else:
                    wait += 1

            # Step learning rate scheduler
            scheduler.step(loss_val)

            # Track model performance
            train_loss_vec[epoch] = loss_train
            val_loss_vec[epoch] = loss_val
            if log_epochs and epoch % 100 == 99:
                print('Epoch: {} Train Loss: {:.6f} Valid Loss: {:.6f} LR: {:.2e}'
                        .format(epoch + 1, loss_train, loss_val, optimizer.param_groups[0]['lr']), flush=True)
        print(f"Best training epoch: {best_training_epoch}")
        if best_val_weights:
            model.load_state_dict(best_weights)
        if total_epochs == 0:
            total_epochs = epochs # Means it ran through all epochs without stopping or epochs was set to 0.

    # Total num epochs
    if not model.is_supervised():
        epochs = 0

    if model.use_physics_loss() and not model.use_weighted_loss():
        if model.is_supervised():
            patience = physics_epochs # Let go all the way and take the best model.
            if save_model_to:
                pre_trained_path = save_model_to + '_before_fine_tuning'
                torch.save(model.state_dict(), pre_trained_path)
                print(f'Pre-trained weights saved to: {pre_trained_path}')

        # Variables to track best model
        best_weights_physics = best_weights
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)
        physics_fine_tuning_epochs = physics_epochs
        physics_total_epochs = 0
        best_physics_epoch = 0
        # Reset early stopping variables
        best_val_loss_physics = np.Inf
        wait = 0
        for epoch in tqdm(range(physics_fine_tuning_epochs)):
            # Train for some more epochs to fine-tune with physics loss
            model.train()
            loss_train = 0

            for batch_train in loader_train:
                optimizer.zero_grad()
                batch_train = batch_train.to(device)
                pred = model(batch_train)
                hops_to_slack = batch_train.x.shape[-1] - 1
                pq_mask = (batch_train.x[:, hops_to_slack] != 0)
                loss = loss_fn(pred[pq_mask], batch_train.y[pq_mask])

                # Separate the batch into individual graphs for physics loss calculation
                # We use boolean mask (batch_train.batch == i) to select the rows, i.e. nodes, of pred that belong to graph i.
                batch_predictions = [pred[(batch_train.batch == i)] for i in range(batch_train.num_graphs)]
                physics_loss, _ = physics_loss_fn(batch_predictions, batch_train.to_data_list())
                loss += lambda_physics * physics_loss

                loss.backward()
                optimizer.step()
                loss_train += loss.item()*batch_train.num_graphs
            loss_train /= len(loader_train.dataset)

            # Validate
            model.eval()
            loss_val = 0

            # Disable gradient tracking during validation for efficiency
            with torch.no_grad():
                for batch_val in loader_val:
                    batch_val = batch_val.to(device)
                    pred = model(batch_val)
                    hops_to_slack = batch_val.x.shape[-1] - 1

                    # Separate the batch into individual graphs for physics loss calculation
                    batch_predictions = [pred[(batch_val.batch == i)] for i in range(batch_val.num_graphs)]
                    loss, _ = physics_loss_fn(batch_predictions, batch_val.to_data_list())

                    loss_val += loss.item()*batch_val.num_graphs
            loss_val /= len(loader_val.dataset)

            # Early stopping and update of best model
            if early_stopping or best_val_weights:
                if loss_val <= best_val_loss_physics:
                    wait = 0
                    best_weights_physics = model.state_dict()
                    best_val_loss_physics = loss_val
                    corresponding_train_loss = loss_train
                    best_physics_epoch = epoch + 1
                elif wait >= patience and early_stopping:
                    physics_total_epochs = epoch + 1
                    break
                else:
                    wait += 1

            if log_epochs and epoch % 10 == 9:
                print('Physics Fine-tuning Epoch: {} Train Loss: {:.6f} Valid Loss: {:.6f} LR: {:.2e}'
                        .format(epoch + 1, loss_train, loss_val, optimizer.param_groups[0]['lr']), flush=True)

        print(f"Best physics fine-tuning epoch: {best_physics_epoch}")

        # Override with physics fine-tuned model
        best_weights = best_weights_physics
        if best_val_weights:
            model.load_state_dict(best_weights)
        best_val_loss = best_val_loss_physics
        if physics_total_epochs == 0:
            physics_total_epochs = physics_fine_tuning_epochs # Means it ran through all epochs without stopping or fine-tuning epochs was set to 0.
        total_epochs += physics_total_epochs


    # Total training time
    train_time = time.time() - start

    if save_model_to:
        torch.save(model.state_dict(), save_model_to)
        print(f'Model weights saved to: {save_model_to}')

    return train_loss_vec, val_loss_vec, best_val_loss, corresponding_train_loss, total_epochs, train_time

def rmse(y_pred, y_true):
    """
    Compute the root mean squared error (RMSE) between true and predicted values.
    Args:
        y_pred (torch.Tensor): Predicted values of shape (N, D).
        y_true (torch.Tensor): True values of shape (N, D).
    Returns:
        torch.Tensor: RMSE for each dimension (D,).
    """
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2, dim=0))

def rmse_wrapped_va(y_pred, y_true, period=360.0):
    """
    Compute the root mean squared error (RMSE) between true and predicted values.
    Args:
        y_pred (torch.Tensor): Predicted values of shape (N, D), where second column is va_degree.
        y_true (torch.Tensor): True values of shape (N, D), where second column is va_degree.
    Returns:
        torch.Tensor: RMSE for each dimension (D,).
    """
    # Calculate simple difference
    diff = y_true - y_pred

    # Wrap the difference to the interval [-period/2, period/2]
    # This solves an issue where 359 is seen as far from 0.1 degree
    diff[:, 1] = torch.remainder(diff[:, 1] + (period / 2), period) - (period / 2)

    return torch.sqrt(torch.mean(diff ** 2, dim=0))

def mae_with_wrapped_va(y_pred, y_true, period=360.0):
    """
    Compute the mean absolute error (MAE) between true and predicted values, primarily for voltage angle (va_degree).
    Args:
        y_pred (torch.Tensor): Predicted values of shape (N,2) where second column is va_degree.
        y_true (torch.Tensor): True values of shape (N,2) where second column is va_degree.
    Returns:
        torch.Tensor: MAE for voltage angle (va_degree).
    """
    # Calculate simple difference
    diff = y_true - y_pred

    # Wrap the difference to the interval [-period/2, period/2]
    # This solves an issue where 359 is seen as far from 0.1 degree
    diff[:, 1] = torch.remainder(diff[:, 1] + (period / 2), period) - (period / 2)

    return torch.mean(torch.abs(diff), dim=0)

def maxae_with_wrapped_va(y_pred, y_true, period=360.0):
    """
    Compute the mean absolute error (MaxAE) between true and predicted values, primarily for voltage angle (va_degree).
    Args:
        y_pred (torch.Tensor): Predicted values of shape (N,2) where second column is va_degree.
        y_true (torch.Tensor): True values of shape (N,2) where second column is va_degree.
    Returns:
        torch.Tensor: MaxAE for voltage angle (va_degree).
    """
    # Calculate simple difference
    diff = y_true - y_pred

    # Wrap the difference to the interval [-period/2, period/2]
    # This solves an issue where 359 is seen as far from 0.1 degree
    diff[:, 1] = torch.remainder(diff[:, 1] + (period / 2), period) - (period / 2)

    return torch.max(torch.abs(diff), dim=0).values

def get_supervised_metrics(y_pred, y_true):
    """
    Compute supervised metrics for a list of predictions and true values.
    Args:
        y_pred (torch.Tensor): Predicted values of shape (N,2) where N is number of nodes and column is (vm_pu, va_degree).
        y_true (torch.Tensor): True values of shape (N,2) where N is number of nodes and column is (vm_pu, va_degree).
    Returns:
        np.array: Array ofsupervised metrics for each graph in the batch.
            Array of shape (num_graphs, 4) where the columns are (mae_vm, mae_va, maxae_vm, maxae_va) for that graph.
    """
    supervised_metrics = np.concatenate([mae_with_wrapped_va(y_pred, y_true).cpu().numpy(), maxae_with_wrapped_va(y_pred, y_true).cpu().numpy()])
    return supervised_metrics

def get_power_mismatch_metrics(physics_loss_fn, batch_predictions, batch_data):
    """
    Compute power mismatch metrics for a batch of predictions and corresponding data.
    Args:
        physics_loss_fn: The physics loss function that also returns mismatch metrics.
        batch_predictions: List of predicted values for each graph in the batch.
        batch_data: List of the original batch data containing the true values and graph information.
    Returns:
        list: List of mismatch metrics for each graph in the batch, or None if no metrics are returned.
            List of shape (num_graphs, 3) where each row contains (S_mismatch, S_mismatch_max, S_mismatch_slack) for that graph.
    """
    # mis_metrics_list is a list of dicts, one for each graph in the batch, containing the mismatch metrics for that graph
    _, mis_metrics_list = physics_loss_fn(batch_predictions, batch_data, pq_mismatch_metrics=True)
    if mis_metrics_list:
        mis_metrics = [np.array((m["S_mismatch"], m["S_mismatch_max"], m["S_mismatch_slack"])) for m in mis_metrics_list]
        return mis_metrics
    return None


def test(model,
         device,
         loader_test):
    """
    Evaluate a PyTorch model on a test dataset and compute RMSE for voltage magnitude and angle.
    Args:
        model (torch.nn.Module): The PyTorch model to be evaluated.
        device (torch.device): The device to run the evaluation on (CPU or GPU).
        loader_test (torch.utils.data.DataLoader): DataLoader for the test dataset.
    Returns:
        tuple: ([**mae_vm_metrics, **mae_va_metrics, **S_mismatch_metrics, **S_mismatch_slack_metrics], raw_predictions)
            - mae_vm_metrics (list of float): List of median absolute errors for voltage magnitude (median, max, q1, q3).
            - mae_va_metrics (list of float): List of median absolute errors for voltage angle (median, max, q1, q3).
            - S_mismatch_metrics (list of float): List of median apparent power mismatches (median, max, q1, q3).
            - S_mismatch_slack_metrics (list of float): List of median slack apparent power mismatches (median, max, q1, q3).
            - raw_predictions (list): List of raw predictions and true values for each PQ bus in the test set, for later analysis.
                Each element is a tuple (grid_name, sample_id, node_index, vm_pred, va_pred, vm_true, va_true) for a single PQ bus.
    """
    model.eval()
    all_supervised_metrics = [] # To store supervised metrics for all graphs in the test set
    all_mismatch_metrics = [] # To store mismatch metrics for all graphs in the test set
    raw_predictions = []

    physics_loss_fn = create_batch_physics_loss(device=device, is_complex=model.is_complex()) # Create physics loss function for batches

    if model.is_analytical():
        # Do not need to do this on GPU. Run sequentially on cpu for now.
        device = 'cpu'
        model = model.to(device)
        with torch.no_grad():
            for data in loader_test.dataset:
                data = data.to(device)
                prediction = model(data)
                hops_to_slack = data.x.shape[-1] - 1
                pq_mask = (data.x[:, hops_to_slack] != 0)

                ## Supervised Metrics: [mae_vm, mae_va, maxae_vm, maxae_va]
                pred_pq = prediction[pq_mask]
                true_y_pq = data.y[pq_mask]
                supervised_metrics = get_supervised_metrics(pred_pq, true_y_pq)
                all_supervised_metrics.append(supervised_metrics)

                ## Raw Predictions: for later analysis, indexed by sample in the dataset
                for j in range(data.num_nodes):
                    if pq_mask[j]: # Only save predictions for PQ buses
                        # sample_row: (grid_name, sample_id, node_index, vm_pred, va_pred, vm_true, va_true)
                        sample_row = np.array([data.grid_name, data.sample_id, j])
                        sample_row = np.concatenate((sample_row, prediction[j].cpu().flatten(), data.y[j].cpu().flatten()))
                        raw_predictions.append(sample_row)

                ## Power Mismatch Metrics for PQ Buses (for analysis, not used in loss)
                # Calculate power mismatch for pq buses. No batching for analytical model, so we wrap in a list to reuse the same function.
                mismatch_metrics = get_power_mismatch_metrics(physics_loss_fn, [prediction], [data])
                if mismatch_metrics is not None:
                    all_mismatch_metrics.extend(mismatch_metrics)
    else:
        # Disable gradient tracking during testing for efficiency and correctness
        with torch.no_grad():
            for batch_test in loader_test:
                batch_test = batch_test.to(device)
                prediction = model(batch_test)
                hops_to_slack = batch_test.x.shape[-1] - 1
                pq_mask = (batch_test.x[:, hops_to_slack] != 0)

                # Per-graph metric calculation to deal with different graph sizes.
                batch_indices = batch_test.batch.cpu().numpy() # Shape: [num_nodes_in_batch]
                for i in range(batch_test.num_graphs):
                    graph_filter = (batch_test.batch == i)
                    prediction_i = prediction[graph_filter]
                    true_y_i = batch_test.y[graph_filter]
                    pq_mask_i = pq_mask[graph_filter]
                    pred_pq_i = prediction_i[pq_mask_i]
                    true_y_pq_i = true_y_i[pq_mask_i]
                    if model.is_complex():
                        # For complex models, convert complex voltage to [:, [vm_pu, va_rad]]
                        pred_pq_i = torch.cat([pred_pq_i.abs(), pred_pq_i.angle()], dim=1)
                        true_y_pq_i = torch.cat([true_y_pq_i.abs(), true_y_pq_i.angle()], dim=1)
                        # Convert va to degrees so we get [:, [vm_pu, va_degree]]
                        pred_pq_i[:, 1] = pred_pq_i[:, 1] * 180.0 / torch.pi
                        true_y_pq_i[:, 1] = true_y_pq_i[:, 1] * 180.0 / torch.pi

                    ## Supervised Metrics: [mae_vm, mae_va, maxae_vm, maxae_va]
                    supervised_metrics = get_supervised_metrics(pred_pq_i, true_y_pq_i)
                    all_supervised_metrics.append(supervised_metrics)

                    ## Raw Predictions: for later analysis, indexed by sample in the dataset
                    sample_indices = np.where(batch_indices == i)[0] # Indices of nodes belonging to graph i
                    grid_name = batch_test.grid_name[i] # Same for all nodes in the graph
                    sample_id = batch_test.sample_id[i].cpu().numpy() # Same for all nodes in the graph
                    for j in range(len(sample_indices)): # Number of nodes in graph i
                        if pq_mask[sample_indices[j]]: # Only save predictions for PQ buses
                            # sample_row: (grid_name, sample_id, node_index, vm_pred, va_pred, vm_true, va_true)
                            sample_row = np.array([grid_name, sample_id, j])
                            vm_va_pred = prediction[sample_indices[j]]
                            vm_va_true = batch_test.y[sample_indices[j]]
                            if model.is_complex():
                                # For complex models, convert complex voltage to [vm_pu, va_rad]
                                vm_va_pred = torch.cat([vm_va_pred.abs(), vm_va_pred.angle()])
                                vm_va_true = torch.cat([vm_va_true.abs(), vm_va_true.angle()])
                                # Convert va to degrees so we get [vm_pu, va_degree]
                                vm_va_pred[1] = vm_va_pred[1] * 180.0 / torch.pi
                                vm_va_true[1] = vm_va_true[1] * 180.0 / torch.pi
                            sample_row = np.concatenate((sample_row, vm_va_pred.cpu().flatten(), vm_va_true.cpu().flatten()))
                            raw_predictions.append(sample_row)

                ## Power Mismatch Metrics for PQ Buses (for analysis, not used in loss)
                # Calculate power mismatch for pq buses
                batch_predictions = [prediction[(batch_test.batch == i)] for i in range(batch_test.num_graphs)]
                mismatch_metrics = get_power_mismatch_metrics(physics_loss_fn, batch_predictions, batch_test.to_data_list())
                if mismatch_metrics is not None:
                    all_mismatch_metrics.extend(mismatch_metrics)


    mae_vm_median = mae_vm_max = mae_vm_q1 = mae_vm_q3 = 0
    mae_va_median = mae_va_max = mae_va_q1 = mae_va_q3 = 0
    if all_supervised_metrics:
        # Shape: (num_graphs, 4) with columns [mae_vm, mae_va, mae_vm_max, mae_va_max]
        all_supervised_metrics = np.array(all_supervised_metrics)
        # VM
        mae_vm_median = np.median(all_supervised_metrics[:, 0])
        mae_vm_max = np.max(all_supervised_metrics[:, 2])
        mae_vm_q1 = np.percentile(all_supervised_metrics[:, 0], 25)
        mae_vm_q3 = np.percentile(all_supervised_metrics[:, 0], 75)
        # VA
        mae_va_median = np.median(all_supervised_metrics[:, 1])
        mae_va_max = np.max(all_supervised_metrics[:, 3])
        mae_va_q1 = np.percentile(all_supervised_metrics[:, 1], 25)
        mae_va_q3 = np.percentile(all_supervised_metrics[:, 1], 75)

    S_mismatch_median = S_mismatch_max = S_mismatch_q1 = S_mismatch_q3 = 0
    S_mismatch_slack_median = S_mismatch_slack_max = S_mismatch_slack_q1 = S_mismatch_slack_q3 = 0
    if all_mismatch_metrics:
        # Shape: (num_graphs, 3) with columns [S_mismatch, S_mismatch_max, S_mismatch_slack]
        all_mismatch_metrics = np.array(all_mismatch_metrics)

        S_mismatch_median = np.median(all_mismatch_metrics[:, 0])
        S_mismatch_max = np.max(all_mismatch_metrics[:, 1])
        S_mismatch_q1 = np.percentile(all_mismatch_metrics[:, 0], 25)
        S_mismatch_q3 = np.percentile(all_mismatch_metrics[:, 0], 75)

        S_mismatch_slack_median = np.median(all_mismatch_metrics[:, 2])
        S_mismatch_slack_max = np.max(all_mismatch_metrics[:, 2])
        S_mismatch_slack_q1 = np.percentile(all_mismatch_metrics[:, 2], 25)
        S_mismatch_slack_q3 = np.percentile(all_mismatch_metrics[:, 2], 75)

    metrics = [
        mae_vm_median, mae_vm_max, mae_vm_q1, mae_vm_q3,
        mae_va_median, mae_va_max, mae_va_q1, mae_va_q3,
        S_mismatch_median, S_mismatch_max, S_mismatch_q1, S_mismatch_q3,
        S_mismatch_slack_median, S_mismatch_slack_max, S_mismatch_slack_q1, S_mismatch_slack_q3,
    ]

    return metrics, raw_predictions
