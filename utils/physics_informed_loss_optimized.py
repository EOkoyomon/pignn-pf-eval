import numpy as np
import torch

def extract_pandapower_matrices(ppci):
    """Extract matrices from a single pandapower network."""
    Ybus = ppci["Ybus"]
    Sbus = ppci["Sbus"]
    V = ppci["V"]
    ref = ppci["ref"]
    pv = ppci["pv"]
    pq = ppci["pq"]
    baseMVA = ppci["baseMVA"]
    
    return Ybus, Sbus, V, ref, pv, pq, baseMVA

def calculate_power_mismatch(Ybus, V, Sbus, ref, pv, pq):
    """
    Calculate power flow mismatch using pandapower's exact formulation.
    This replicates the _evaluate_Fx function for non-distributed slack case.

    Args:
        Ybus: Bus admittance matrix
        V: Complex voltage vector
        Sbus: Bus power injection vector
        ref: Reference bus indices
        pv: PV bus indices
        pq: PQ bus indices

    Returns:
        F: Power mismatch vector
        mis: Complex power mismatch at all buses
    """
    # Calculate complex power mismatch at all buses
    # This is the core power flow equation: S_calc - S_specified
    Ybus_V = torch_sparse_mm_complex(Ybus, V.unsqueeze(1)).squeeze(1)
    mis = V * torch.conj(Ybus_V) - Sbus

    # For non-distributed slack case, extract mismatches according to bus types:
    # - PV buses: only real power mismatch
    # - PQ buses: both real and reactive power mismatches
    # - Reference buses: excluded from mismatch calculation
    F = torch.cat([mis[pv].real, mis[pq].real, mis[pq].imag])

    return F, mis

def scipy_sparse_to_torch_sparse(scipy_matrix, device='cpu'):
    """Convert scipy sparse matrix to PyTorch SparseTensor."""
    scipy_matrix = scipy_matrix.tocoo()

    # Extract indices and values
    indices = torch.from_numpy(np.vstack((scipy_matrix.row, scipy_matrix.col))).long()
    values = torch.from_numpy(scipy_matrix.data).to(torch.complex64)
    size = scipy_matrix.shape

    # Create native PyTorch COO tensor
    sparse_tensor = torch.sparse_coo_tensor(indices, values, size, device=device)
    # Convert to CSR layout for highly optimized matrix multiplication
    return sparse_tensor.to_sparse_csr()

def torch_sparse_mm_complex(sparse_tensor, dense_tensor):
    """Sparse-dense matrix multiplication for complex tensors."""
    # Native PyTorch handles complex sparse @ complex dense perfectly!
    return sparse_tensor @ dense_tensor

class OptimizedBatchPhysicsInformedLoss(torch.nn.Module):
    """
    Optimized batch-compatible physics-informed loss function.
    
    This version maintains the same computational semantics as the original
    but optimizes tensor operations and caching for better performance.
    """

    def __init__(self, device='cpu', is_complex=False, grid_loss_reduction='sum', slack_only=False, **kwargs):
        super(OptimizedBatchPhysicsInformedLoss, self).__init__()
        self.device = device
        self.is_complex = is_complex
        self.grid_loss_reduction = grid_loss_reduction
        self.slack_only = slack_only

    def _get_network_matrices(self, data):
        """Get or compute network matrices with optimized caching."""
        # Extract matrices
        ppci = data.ppci
        Ybus, Sbus, V_ref, ref, pv, pq, baseMVA = extract_pandapower_matrices(ppci)

        # Convert to optimized PyTorch tensors
        Ybus_torch = scipy_sparse_to_torch_sparse(Ybus).to(self.device)
        Sbus_torch = torch.from_numpy(Sbus).to(torch.complex64).to(self.device)

        # Use the correct slack power from data if available, otherwise fall back to Sbus[ref]
        if hasattr(data, 'slack_power'):
            if self.is_complex:
                slack_power_complex = torch.tensor(data.slack_power, dtype=torch.complex64).to(self.device)
            else:
                slack_power_complex = torch.complex(data.slack_power[0], data.slack_power[1]).to(self.device)
            # Change sign because pandapower is consumer model (positive for load, negative for generation), but ppci in injection model.
            Sbus_torch[ref] = -1*slack_power_complex

        # Store bus type indices as tensors for faster indexing
        ref_torch = torch.from_numpy(ref).long().to(self.device)
        pv_torch = torch.from_numpy(pv).long().to(self.device)
        pq_torch = torch.from_numpy(pq).long().to(self.device)

        # Pre-compute reference solution
        V_ref_complex = torch.from_numpy(V_ref).to(torch.complex64).to(self.device)

        network_data = {
            'Ybus': Ybus_torch,
            'Sbus': Sbus_torch,
            'ref': ref_torch,
            'pv': pv_torch,
            'pq': pq_torch,
            'baseMVA': baseMVA,
            'V_ref': V_ref_complex,
        }
        return network_data
    
    def _map_net_predictions_to_ppci_optimized(self, net_predictions, network_data):
        """Optimized version of prediction mapping."""
        predictions_copy = net_predictions.clone()
        predictions_copy = predictions_copy.squeeze(1)  # Remove last dim if complex. [num_buses, 1] -> [num_buses]

        if self.is_complex:
            ppci_predictions = network_data["V_ref"].clone()
        else:
            vm_pu = torch.abs(network_data["V_ref"]).real
            va_degree = torch.angle(network_data["V_ref"]).real * (180.0 / torch.pi)
            ppci_predictions = torch.stack([vm_pu, va_degree], dim=1)


        num_predictions = len(predictions_copy)
        num_ppci_buses = len(network_data["Sbus"])

        # Simple mapping for first N buses, but skip slack bus
        min_buses = min(num_predictions, num_ppci_buses)
        ppci_predictions[1:min_buses] = predictions_copy[1:min_buses]

        return ppci_predictions
    
    def _calculate_single_network_loss_optimized(self, predictions, network_data, pq_mismatch_metrics=False):
        """Optimized single network loss calculation."""
        # Map predictions efficiently  
        ppci_predictions = self._map_net_predictions_to_ppci_optimized(predictions, network_data)

        if self.is_complex:
            V = ppci_predictions
        else:
            # Vectorized voltage conversion
            vm_pu = ppci_predictions[:, 0]
            va_degree = ppci_predictions[:, 1]
            va_rad = va_degree * (torch.pi / 180.0)

            # Use efficient complex number creation
            cos_va = torch.cos(va_rad)
            sin_va = torch.sin(va_rad)
            V = vm_pu * torch.complex(cos_va, sin_va)

        # Calculate power mismatch using proper bus type filtering
        F, mis = calculate_power_mismatch(network_data['Ybus'], V, network_data['Sbus'],
                                        network_data['ref'], network_data['pv'], network_data['pq'])
        if self.slack_only:
            ref = network_data['ref']
            F = torch.cat([mis[ref].real, mis[ref].imag]) # Only consider slack bus mismatch for loss
        if self.grid_loss_reduction == 'mean':
            loss = torch.mean(F**2)
        elif self.grid_loss_reduction == 'sum':
            loss = torch.sum(F**2)
        else:
            raise ValueError(f"Invalid grid loss reduction type: {self.grid_loss_reduction}")

        mis_metrics = None
        if pq_mismatch_metrics:
            with torch.no_grad():
                Sbus = network_data['Sbus']
                pq = network_data['pq']
                ref = network_data['ref']

                # S_norm, because per unit values are more interpretable and comparable across different grid sizes and load levels
                consumer_mask = Sbus[pq].real > 0
                producer_mask = Sbus[pq].real < 0
                S_norm = torch.max(torch.sum(Sbus[pq][consumer_mask]).abs(), torch.sum(Sbus[pq][producer_mask]).abs())

                # Normalized mismatch metrics for pq buses and slack bus
                S_mismatch = mis[pq].abs() / S_norm
                S_mismatch_slack = mis[ref].abs() / S_norm

                mis_metrics = {
                    "S_mismatch": S_mismatch.mean().item(),
                    "S_mismatch_max": S_mismatch.max().item(),
                    "S_mismatch_slack": S_mismatch_slack.mean().item(),
                }

        return loss, mis_metrics
    
    def forward(self, batch_predictions, batch_data, pq_mismatch_metrics=False):
        """
        Calculate physics-informed loss with batched matrix operations for better performance.
        Groups networks by structure and processes them in parallel.
        Args:
            batch_predictions: List of tensors with network predictions for each graph in the batch.
            batch_data: List of data objects containing network information for each graph.
            pq_mismatch_metrics: If True, also return detailed mismatch metrics for pq buses for analysis.
        Returns:
            Average physics-informed loss across the batch.
            If pq_mismatch_metrics is True, also returns a dict of mismatch metrics for each graph.
        """
        if len(batch_predictions) == 0 or len(batch_data) == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        
        # Group data by network structure (grid_name)
        groups = self._group_by_structure(batch_predictions, batch_data)
        
        batch_losses = []
        batch_pq_mismatch_results = []
        
        for group_data in groups.values():
            if len(group_data['predictions']) == 1:
                # Single graph - use original method
                predictions = group_data['predictions'][0]
                data = group_data['data'][0]
                network_data = self._get_network_matrices(data)
                loss, pq_mismatch = self._calculate_single_network_loss_optimized(predictions, network_data, pq_mismatch_metrics=pq_mismatch_metrics)
                batch_losses.append(loss)
                if pq_mismatch_metrics:
                    batch_pq_mismatch_results.append(pq_mismatch)
            else:
                # Multiple graphs with same structure - use batched method
                batched_loss, batch_pq_mismatch = self._calculate_batched_network_loss(
                    group_data['predictions'], 
                    group_data['data'],
                    pq_mismatch_metrics=pq_mismatch_metrics
                )
                batch_losses.extend(batched_loss)
                if pq_mismatch_metrics:
                    batch_pq_mismatch_results.extend(batch_pq_mismatch)
        
        # Return average loss across batch (same as original)
        return torch.stack(batch_losses).mean(), batch_pq_mismatch_results if pq_mismatch_metrics else None

    def _group_by_structure(self, batch_predictions, batch_data):
        """Group data by network structure for batched processing."""
        groups = {}
        
        for predictions, data in zip(batch_predictions, batch_data):
            # Use grid_name and Sbus combination. Some grids can have different
            # length Sbus and vice versa.
            key = f"{data.grid_name}_{len(data.ppci['Sbus'])}"
            
            if key not in groups:
                groups[key] = {'predictions': [], 'data': []}
            
            groups[key]['predictions'].append(predictions)
            groups[key]['data'].append(data)
        
        return groups
    
    def _calculate_batched_network_loss(self, batch_predictions, batch_data, pq_mismatch_metrics=False):
        """Calculate loss for multiple networks with same structure in parallel."""
        if len(batch_predictions) == 0:
            return []
        
        # Get network structure from first graph (all should be identical)
        reference_data = batch_data[0]
        reference_network_data = self._get_network_matrices(reference_data)
        
        # Stack predictions for batched processing
        stacked_predictions = torch.stack(batch_predictions)  # [batch_size, num_nodes, 2] or [batch_size, num_nodes, 1] for complex
        
        # Extract and stack variable data (Sbus, V_ref) from all graphs
        sbus_batch = []
        v_ref_batch = []
        ybus_list = []
        
        for data in batch_data:
            network_data = self._get_network_matrices(data)
            sbus_batch.append(network_data['Sbus'])
            v_ref_batch.append(network_data['V_ref'])
            ybus_list.append(network_data['Ybus'])
        
        sbus_stacked = torch.stack(sbus_batch)  # [batch_size, num_buses]
        v_ref_stacked = torch.stack(v_ref_batch)  # [batch_size, num_buses]
        
        # Perform batched computation
        losses, batch_pq_mismatch = self._calculate_batched_power_mismatch(
            stacked_predictions, 
            ybus_list,
            sbus_stacked,
            reference_network_data['ref'],
            reference_network_data['pv'],
            reference_network_data['pq'],
            v_ref_stacked,
            pq_mismatch_metrics=pq_mismatch_metrics
        )
        
        return losses, batch_pq_mismatch if pq_mismatch_metrics else None
    
    def _calculate_batched_power_mismatch(self, batch_predictions, batch_Ybus, batch_Sbus, ref, pv, pq, batch_V_ref, pq_mismatch_metrics=False):
        """Calculate power mismatch for a batch of networks with identical structure."""
        batch_predictions = batch_predictions.squeeze(2)  # Remove last dim if complex. [batch_size, num_buses, 1] -> [batch_size, num_buses]
        batch_size = batch_predictions.shape[0]

        if self.is_complex:
            # Directly use complex voltages
            batch_ppci_predictions = batch_V_ref.clone()
        else:
            # Vectorized mapping of predictions to full bus vectors
            batch_vm_ref = torch.abs(batch_V_ref).real  # [batch_size, num_buses]
            batch_va_ref = torch.angle(batch_V_ref).real * (180.0 / torch.pi)  # [batch_size, num_buses]

            # Initialize with reference values
            batch_ppci_predictions = torch.stack([batch_vm_ref, batch_va_ref], dim=2)  # [batch_size, num_buses, 2]
        
        # Update with actual predictions (skip slack bus at index 0)
        num_predictions = batch_predictions.shape[1]
        num_ppci_buses = batch_ppci_predictions.shape[1]
        min_buses = min(num_predictions, num_ppci_buses)
        
        if min_buses > 1:  # Skip slack bus
            batch_ppci_predictions[:, 1:min_buses] = batch_predictions[:, 1:min_buses]
        
        if self.is_complex:
            # Directly use complex voltages
            batch_V = batch_ppci_predictions  # [batch_size, num_buses]
        else:
            # Vectorized conversion to complex voltages
            batch_vm_pu = batch_ppci_predictions[:, :, 0]  # [batch_size, num_buses]
            batch_va_degree = batch_ppci_predictions[:, :, 1]  # [batch_size, num_buses]
            batch_va_rad = batch_va_degree * (torch.pi / 180.0)

            batch_cos_va = torch.cos(batch_va_rad)
            batch_sin_va = torch.sin(batch_va_rad)
            batch_V = batch_vm_pu * torch.complex(batch_cos_va, batch_sin_va)  # [batch_size, num_buses]
        
        # Batched power mismatch calculation
        batch_losses = []
        batch_pq_mismatch_results = []
        
        # For now, still calculate each graph separately since sparse matrix ops are complex to batch
        # TODO: Could be further optimized with block-diagonal sparse matrices
        for i in range(batch_size):
            V = batch_V[i]
            Sbus = batch_Sbus[i]
            Ybus = batch_Ybus[i]
            
            # Calculate power mismatch (reuse existing function)
            F, mis = calculate_power_mismatch(Ybus, V, Sbus, ref, pv, pq)
            if self.slack_only:
                F = torch.cat([mis[ref].real, mis[ref].imag]) # Only consider slack bus mismatch for loss
            if self.grid_loss_reduction == 'mean':
                loss = torch.mean(F**2)
            elif self.grid_loss_reduction == 'sum':
                loss = torch.sum(F**2)
            else:
                raise ValueError(f"Invalid physics loss grid_loss_reduction type: {self.grid_loss_reduction}") 
            batch_losses.append(loss)

            mis_metrics = None
            if pq_mismatch_metrics:
                with torch.no_grad():
                    # S_norm, because per unit values are more interpretable and comparable across different grid sizes and load levels
                    consumer_mask = Sbus[pq].real > 0
                    producer_mask = Sbus[pq].real < 0
                    S_norm = torch.max(torch.sum(Sbus[pq][consumer_mask]).abs(), torch.sum(Sbus[pq][producer_mask]).abs())

                    # Normalized mismatch metrics for pq buses and slack bus
                    S_mismatch = mis[pq].abs() / S_norm
                    S_mismatch_slack = mis[ref].abs() / S_norm

                    mis_metrics = {
                        "S_mismatch": S_mismatch.mean().item(),
                        "S_mismatch_max": S_mismatch.max().item(),
                        "S_mismatch_slack": S_mismatch_slack.mean().item(),
                    }
                    batch_pq_mismatch_results.append(mis_metrics)
        
        return batch_losses, batch_pq_mismatch_results if pq_mismatch_metrics else None

    def verify_batch(self, batch_data):
        """Verify the loss function with pandapower reference solutions."""
        results = []
        pytorch_loss = 0.0
        pandapower_loss = 0.0
        
        with torch.no_grad():
            batch_predictions = [batch_data.y[(batch_data.batch == i)] for i in range(batch_data.num_graphs)]
            loss = self.forward(batch_predictions, batch_data.to_data_list())
            pytorch_loss += loss.item()*len(batch_data)

            for _, data in enumerate(batch_data.to_data_list()):
                network_data = self._get_network_matrices(data)

                if self.is_complex:
                    ref_predictions = network_data["V_ref"].clone()[:len(data.x)].reshape(-1, 1)  # [num_buses, 1]
                else:
                    # Convert reference solution to expected format
                    vm_ref = torch.abs(network_data['V_ref']).real
                    va_ref = torch.angle(network_data['V_ref']).real * (180.0 / torch.pi)
                    ref_predictions = torch.stack([vm_ref, va_ref], dim=1)[:len(data.x)]
                
                # Calculate loss with reference solution
                ref_loss, _ = self._calculate_single_network_loss_optimized(ref_predictions, network_data)
                pandapower_loss += ref_loss.item()
                
                results.append({
                    'num_buses': len(network_data['Sbus']),
                    'num_pv_buses': len(network_data['pv']),
                    'num_pq_buses': len(network_data['pq']),
                    'reference_loss': ref_loss.item()
                })

        pytorch_loss /= len(batch_data)
        pandapower_loss /= len(batch_data)
        return results, pytorch_loss, pandapower_loss

    def verify_data(self, data):
        """Verify the loss function with pandapower reference solutions."""
        results = []

        with torch.no_grad():
            network_data = self._get_network_matrices(data)

            if self.is_complex:
                ref_predictions = network_data["V_ref"].clone()[:len(data.x)].reshape(-1, 1)  # [num_buses, 1]
            else:
                # Convert reference solution to expected format
                vm_ref = torch.abs(network_data['V_ref']).real
                va_ref = torch.angle(network_data['V_ref']).real * (180.0 / torch.pi)
                ref_predictions = torch.stack([vm_ref, va_ref], dim=1)[:len(data.x)]

            # Calculate loss with reference solution
            ref_loss, _ = self._calculate_single_network_loss_optimized(ref_predictions, network_data)

            results.append({
                'num_buses': len(network_data['Sbus']),
                'num_pv_buses': len(network_data['pv']),
                'num_pq_buses': len(network_data['pq']),
                'reference_loss': ref_loss.item()
            })

            print(f"Network {0}: Reference loss = {ref_loss.item():.6e}")

        return results

# Factory functions
def create_batch_physics_loss(device='cpu', is_complex=False, grid_loss_reduction='sum', slack_only=False, **kwargs):
    """Create optimized batch physics loss function."""
    return OptimizedBatchPhysicsInformedLoss(device=device, is_complex=is_complex, grid_loss_reduction=grid_loss_reduction, slack_only=slack_only, **kwargs)
