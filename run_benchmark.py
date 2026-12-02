import argparse
import os

import numpy as np
import pandas as pd
import torch

from models.models import (
    DC_PF,
    DC_PF_Slack,
    GCN_ENGAGE,
    GroundTruth,
    DistFlow,
    LinDistFlow,
    NormedGAT,
    NormedGAT_Complex,
    NormedGAT_PhysicsLoss_Supervised,
    NormedGAT_Residuals,
    NormedGAT_Wide,
    NormedGAT_Wide_Complex,
    NormedGAT_Wide_PhysicsLoss_Supervised,
    NormedGAT_Wide_Residuals,
    NormedGNN,
    NormedGNN_Complex,
    NormedGNN_Complex_PhysicsLoss,
    NormedGNN_Complex_Residuals,
    NormedGNN_PhysicsLoss_Supervised,
    NormedGNN_PhysicsLoss_Unsupervised,
    NormedGNN_PhysicsLoss_Weighted,
    NormedGNN_Residuals,
    NormedGNN_Residuals_PhysicsLoss,
    Sensor,
)
from models.powerflownet import PowerFlowNet
from utils.data_utils import get_dataloaders
from utils.training_utils import (
    create_log_dir,
    get_device,
    get_dist_grid_codes,
    get_model_save_path,
    plot_loss,
    setup_seeds,
    test,
    train,
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        required=True,
    )
    parser.add_argument(
        "--model",
        default=["n-gnn"],
        nargs="+",
        choices=["ALL"] + list(MODEL_CLASSES.keys()),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--physics_epochs",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--lambda_physics",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--save_results",
        action="store_true"
    )
    parser.add_argument(
        "--plot",
        action="store_true"
    )
    parser.add_argument(
        "--save_model",
        action="store_true"
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true"
    )
    parser.add_argument(
        "--eval_only",
        action="store_true"
    )
    parser.add_argument(
        "--load_model_dir",
        required=False,
    )
    parser.add_argument(
        "--load_model_name",
        required=False,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--device",
        required=False,
        default=get_device()
    )
    args = parser.parse_args()
    return args

def evaluate_performance(model_class,
                         device,
                         loader_train,
                         loader_val,
                         loader_test,
                         epochs=100,
                         physics_epochs=0,
                         lambda_physics=1e-8,
                         log_dir=None,
                         plot=False,
                         save_model=False,
                         eval_only=False,
                         load_model_dir=None,
                         model_load_experiment_id='0',
                         experiment_id='0'):
    # Log information about training run
    learning_rate=0.0001
    early_stopping=True
    patience=750
    best_val_weights=True
    print(f'\n{locals()}', flush=True)
    if log_dir:
        # Log locals to config file
        config_path = os.path.join(log_dir, f'config_{experiment_id}.txt')
        with open(config_path, 'w') as f:
            for key, value in locals().items():
                f.write(f'{key}: {value}\n')

    model_weights_path = ''
    if save_model or plot:
        assert log_dir, 'Need to pass a log_dir path in order to save model or plot loss'
    if save_model:
        model_weights_path = get_model_save_path(log_dir, experiment_id)

    # PyTorch setup
    print(f"Training using {device}", flush=True)

    # Create model
    test_sample = next(iter(loader_test))
    input_dim = test_sample.x.shape[1]
    input_dim += test_sample.slack_info.shape[0] // loader_test.batch_size  # Adjust input dim to account for slack info
    model = model_class(input_dim=input_dim).to(device)
    if not model.is_supervised():
        learning_rate *= 10

    if load_model_dir:
        load_model_path = get_model_save_path(load_model_dir,
                                              model_id=model_load_experiment_id)
        model.load_state_dict(torch.load(load_model_path,
                                         weights_only=True,
                                         map_location=device))

    train_loss_vec = val_loss_vec = best_val_loss = corresponding_train_loss = total_epochs = train_time = 0
    if not eval_only:
        # Train the model
        train_loss_vec, val_loss_vec, best_val_loss, corresponding_train_loss, total_epochs, train_time = \
            train(model=model,
                device=device,
                loader_train=loader_train,
                loader_val=loader_val,
                epochs=epochs,
                physics_epochs=physics_epochs,
                lambda_physics=lambda_physics,
                learning_rate=learning_rate,
                early_stopping=early_stopping,
                patience=patience,
                best_val_weights=best_val_weights,
                save_model_to=model_weights_path,
                log_epochs=(log_dir is not None))

        # Plot the model
        if plot:
            plot_loss(log_dir,
                    model_class.__name__,
                    train_loss_vec,
                    val_loss_vec,
                    fig_id=experiment_id)

    # Test the model
    metrics, raw_predictions = test(model=model,
                                            device=device,
                                            loader_test=loader_test)

    return metrics, raw_predictions, best_val_loss, corresponding_train_loss, total_epochs, train_time

# Get models to evaluate
MODEL_CLASSES = {
    "gcn-engage": GCN_ENGAGE,
    "ground-truth": GroundTruth,
    "dist-flow": DistFlow,
    "lin-dist-flow": LinDistFlow,
    "n-gnn": NormedGNN,
    "n-gnn-residuals": NormedGNN_Residuals,
    "n-gnn-loss-supervised": NormedGNN_PhysicsLoss_Supervised,
    "n-gnn-loss-unsupervised": NormedGNN_PhysicsLoss_Unsupervised,
    "n-gnn-loss-weighted": NormedGNN_PhysicsLoss_Weighted,
    "n-gnn-complex": NormedGNN_Complex,
    "n-gnn-complex-loss": NormedGNN_Complex_PhysicsLoss,
    "n-gnn-complex-residuals": NormedGNN_Complex_Residuals,
    "n-gnn-residuals-loss": NormedGNN_Residuals_PhysicsLoss,
    "n-gat": NormedGAT,
    "n-gat-residuals": NormedGAT_Residuals,
    "n-gat-loss-supervised": NormedGAT_PhysicsLoss_Supervised,
    "n-gat-complex": NormedGAT_Complex,
    "n-gat-wide": NormedGAT_Wide,
    "n-gat-wide-residuals": NormedGAT_Wide_Residuals,
    "n-gat-wide-loss-supervised": NormedGAT_Wide_PhysicsLoss_Supervised,
    "n-gat-wide-complex": NormedGAT_Wide_Complex,
    "dc-pf": DC_PF,
    "dc-pf-slack": DC_PF_Slack,
    "sensor": Sensor,
    "pfnet": PowerFlowNet,
}
COMPLEX_MODELS = [NormedGNN_Complex, NormedGNN_Complex_PhysicsLoss, NormedGNN_Complex_Residuals, NormedGAT_Complex, NormedGAT_Wide_Complex]
ANALYTICAL_MODELS = [DC_PF, DC_PF_Slack, LinDistFlow, DistFlow, GroundTruth, Sensor]
RESULTS_FILE_COLUMNS = [
    'model',
    'testing_grid',
    'mae_vm_median', # p.u.
    'mae_vm_max', # p.u.
    'mae_vm_q1', # p.u.
    'mae_vm_q3', # p.u.
    'mae_va_median', # degrees
    'mae_va_max', # degrees
    'mae_va_q1', # degrees
    'mae_va_q3', # degrees
    'S_mismatch_median', # MVA
    'S_mismatch_max', # MVA
    'S_mismatch_q1', # MVA
    'S_mismatch_q3', # MVA
    'S_mismatch_slack_median', # MVA
    'S_mismatch_slack_max', # MVA
    'S_mismatch_slack_q1', # MVA
    'S_mismatch_slack_q3', # MVA
    'best_val_loss',
    'corresponding_train_loss',
    'total_epochs',
    'train_time',
    'seed',
]

def run_benchmark(args):
    # Argument parsing and validation
    if args.load_model_dir and args.load_model_name:
        assert len(args.model) == 1 and args.model[0].upper() != 'ALL', "When loading a model by name, please specify a single model type (not 'ALL')."

    data_dir = args.data_dir
    device = args.device
    batch_size = args.batch_size
    epochs = args.epochs
    physics_epochs = args.physics_epochs
    lambda_physics = args.lambda_physics
    save_results = args.save_results
    save_predictions = args.save_predictions
    plot = args.plot
    save_model = args.save_model
    eval_only = args.eval_only
    load_model_dir = args.load_model_dir
    load_model_name = args.load_model_name
    
    # Set up training, logging, and experiment cases
    setup_seeds(seed=args.seed)
    
    log_dir = None
    if save_results or save_model or save_predictions or plot:
        # Create a new log directory for each model
        log_dir = create_log_dir()
    
    grids_to_compare = get_dist_grid_codes(scenario=1)
    test_cases = [(grids_to_compare, None)]  # All grids scenario
    for grid in grids_to_compare:
        test_cases.append(([g for g in grids_to_compare if g != grid], grid))  # Leave-one-out scenarios

    # Set up results tracking
    if save_results:
        assert log_dir is not None
        ## Create results summary file with appropriate columns
        results_file = os.path.join(log_dir, 'results_summary.csv')
        column_names = RESULTS_FILE_COLUMNS
        pd.DataFrame(columns=column_names).to_csv(results_file)
        print(f'\nResults will be saved to: {results_file}\n', flush=True)

    if save_predictions:
        assert log_dir is not None
        ## Create raw predictions file for later analysis
        raw_predictions_file = os.path.join(log_dir, 'raw_predictions.csv')
        column_names_raw = [
            'model',
            'testing_grid',
            'grid_name',
            'sample_id',
            'node_index',
            'vm_pred',
            'va_pred',
            'vm_true',
            'va_true'
        ]
        pd.DataFrame(columns=column_names_raw).to_csv(raw_predictions_file)
        print(f'\nPredictions will be saved to: {raw_predictions_file}\n', flush=True)

    models_to_evaluate = []
    if len(args.model) == 1 and args.model[0].upper() == 'ALL':
        models_to_evaluate = list(MODEL_CLASSES.values())
    else:
        models_to_evaluate = [MODEL_CLASSES[m] for m in args.model]

    # Run evaluations
    for training_grids, testing_grid in test_cases:
        # Get data loaders

        need_real_valued_data = len(set(models_to_evaluate) - set(COMPLEX_MODELS)) > 0
        need_complex_valued_data = len(set(models_to_evaluate) & set(COMPLEX_MODELS)) > 0

        # If no real models are being evaluated, skip loading real data
        if need_real_valued_data:
            loader_train_real, loader_val_real, loader_test_real = get_dataloaders(
                data_dir, training_grids, testing_grid, batch_size=batch_size
            )

        # If no complex models are being evaluated, skip loading complex data
        if need_complex_valued_data:
            loader_train_complex, loader_val_complex, loader_test_complex = get_dataloaders(
                data_dir, training_grids, testing_grid, batch_size=batch_size, complex=True
            )
        # Keep track of results
        results = []
        raw_prediction_results = []

        for model in models_to_evaluate:
            # Use complex data loaders for complex models
            if model in COMPLEX_MODELS:
                loader_train, loader_val, loader_test = loader_train_complex, loader_val_complex, loader_test_complex
            else:
                loader_train, loader_val, loader_test = loader_train_real, loader_val_real, loader_test_real
            print('\n--------------------------------------------------', flush=True)
            print(f'\nEvaluating model: {model.__name__} | Testing grid: {testing_grid if testing_grid else "All Grids"}', flush=True)
            # Train and test model
            load_model_name = MODEL_CLASSES[args.load_model_name].__name__ if args.load_model_name else model.__name__
            if model in ANALYTICAL_MODELS:
                metrics, raw_predictions = test(model(), device, loader_test)
                best_val_loss, corresponding_train_loss, total_epochs, train_time = 0, 0, 0, 0
            else:
                metrics, raw_predictions, best_val_loss, corresponding_train_loss, total_epochs, train_time = \
                    evaluate_performance(model_class=model,
                                        device=device,
                                        loader_train=loader_train,
                                        loader_val=loader_val,
                                        loader_test=loader_test,
                                        epochs=epochs,
                                        physics_epochs=physics_epochs,
                                        lambda_physics=lambda_physics,
                                        log_dir=log_dir,
                                        plot=plot,
                                        save_model=save_model,
                                        eval_only=eval_only,
                                        load_model_dir=load_model_dir,
                                        model_load_experiment_id=f"{load_model_name}_{testing_grid if testing_grid else 'all'}",
                                        experiment_id=f"{model.__name__}_{testing_grid if testing_grid else 'all'}")

            if save_results:
                results.append(
                    (
                        model.__name__,
                        testing_grid if testing_grid else 'all',
                        *metrics,
                        best_val_loss,
                        corresponding_train_loss,
                        total_epochs,
                        train_time,
                        args.seed
                    )
                )
            if save_predictions:
                raw_prediction_results.extend([np.concatenate(([model.__name__, testing_grid if testing_grid else 'all'], pred)) for pred in raw_predictions])

            print(f'\nCompleted evaluation for model: {model.__name__}', flush=True)
            mae_vm_median, mae_vm_max, _, _, mae_va_median, mae_va_max, _, _, S_mismatch_median, S_mismatch_max, _, _, S_mismatch_slack_median, S_mismatch_slack_max, _, _ = metrics
            stats = f'time (s): {train_time}\n\tmae_vm_median: {mae_vm_median}\n\tmae_va_median: {mae_va_median}\n\tmae_vm_max: {mae_vm_max}\n\tmae_va_max: {mae_va_max}\n\tS_mismatch_median: {S_mismatch_median}\n\tS_mismatch_max: {S_mismatch_max}\n\tS_mismatch_slack_median: {S_mismatch_slack_median}\n\tS_mismatch_slack_max: {S_mismatch_slack_max}'
            print(stats, flush=True)

        if save_results:
            assert log_dir is not None
            # Append to existing results file after each test case
            assert results_file is not None, "results_file should not be None if save_results is True"
            results_df = pd.DataFrame(results, columns=column_names)
            results_df.to_csv(results_file, mode='a', index=True, header=False)
            print(f'\nAppended results to: {results_file}', flush=True)

        if save_predictions:
            assert log_dir is not None
            # Append raw predictions to existing raw predictions file
            assert raw_predictions_file is not None, "raw_predictions_file should not be None if save_results is True"
            raw_predictions_df = pd.DataFrame(raw_prediction_results, columns=column_names_raw)
            raw_predictions_df.to_csv(raw_predictions_file, mode='a', index=True, header=False)
            print(f'\nAppended raw predictions to: {raw_predictions_file}', flush=True)


        print('\n==================================================', flush=True)

    print('\nAll evaluations completed.', flush=True)

if __name__ == '__main__':
    args = parse_args()
    run_benchmark(args)
