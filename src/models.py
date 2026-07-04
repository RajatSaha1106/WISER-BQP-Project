import torch
import torch.nn as nn
import numpy as np
import pennylane as qml

class ClassicalPINN(nn.Module):
    def __init__(self, layers, activation=nn.Tanh()):
        super(ClassicalPINN, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
        self.activation = activation

    def forward(self, x, t):
        # Concatenate spatial and temporal coordinates
        inputs = torch.cat([x, t], dim=1)
        out = inputs
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i < len(self.layers) - 1:
                out = self.activation(out)
        return out


class QAPINN(nn.Module):
    def __init__(self, 
                 layers, 
                 n_qubits=4, 
                 n_vqc_layers=2, 
                 vqc_position="hidden",  # "input", "hidden", or "output"
                 encoding_type="angle",  # "angle", "iqp"
                 ansatz_type="strongly_entangling",  # "strongly_entangling", "basic", "manual"
                 entanglement_type="linear",  # "linear", "circular", "none" (only for manual ansatz)
                 activation=nn.Tanh()):
        super(QAPINN, self).__init__()
        
        self.n_qubits = n_qubits
        self.n_vqc_layers = n_vqc_layers
        self.vqc_position = vqc_position
        self.encoding_type = encoding_type
        self.ansatz_type = ansatz_type
        self.entanglement_type = entanglement_type
        self.activation = activation
        
        # 1. Define the quantum device and circuit
        self.dev = qml.device("default.qubit", wires=n_qubits)
        
        @qml.qnode(self.dev, interface="torch")
        def vqc_circuit(inputs, weights):
            # inputs shape is either (batch_size, input_dim) or (input_dim,)
            # Let's handle both cases dynamically
            if len(inputs.shape) == 1:
                input_dim = inputs.shape[0] if len(inputs.shape) > 0 else 0
                if self.encoding_type == "iqp" and input_dim > 0:
                    for i in range(self.n_qubits):
                        qml.Hadamard(wires=i)
                    for i in range(self.n_qubits):
                        val = inputs[i % input_dim]
                        qml.RZ(val, wires=i)
                    for i in range(self.n_qubits - 1):
                        val1 = inputs[i % input_dim]
                        val2 = inputs[(i+1) % input_dim]
                        qml.CNOT(wires=[i, i+1])
                        qml.RZ(val1 * val2, wires=i+1)
                        qml.CNOT(wires=[i, i+1])
                elif input_dim > 0:  # angle encoding
                    for i in range(self.n_qubits):
                        val = inputs[i % input_dim]
                        qml.RY(val, wires=i)
            else:
                input_dim = inputs.shape[1]
                if self.encoding_type == "iqp" and input_dim > 0:
                    for i in range(self.n_qubits):
                        qml.Hadamard(wires=i)
                    for i in range(self.n_qubits):
                        val = inputs[:, i % input_dim]
                        qml.RZ(val, wires=i)
                    for i in range(self.n_qubits - 1):
                        val1 = inputs[:, i % input_dim]
                        val2 = inputs[:, (i+1) % input_dim]
                        qml.CNOT(wires=[i, i+1])
                        qml.RZ(val1 * val2, wires=i+1)
                        qml.CNOT(wires=[i, i+1])
                elif input_dim > 0:  # angle encoding
                    for i in range(self.n_qubits):
                        val = inputs[:, i % input_dim]
                        qml.RY(val, wires=i)

            # Apply Variational Ansatz
            if self.ansatz_type == "strongly_entangling":
                qml.templates.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
            elif self.ansatz_type == "basic":
                qml.templates.BasicEntanglerLayers(weights, wires=range(self.n_qubits))
            elif self.ansatz_type == "manual":
                # Custom rot + entanglement structure
                for d in range(self.n_vqc_layers):
                    # Single qubit rotations
                    for i in range(self.n_qubits):
                        qml.RX(weights[d, i, 0], wires=i)
                        qml.RY(weights[d, i, 1], wires=i)
                        qml.RZ(weights[d, i, 2], wires=i)
                    # Entanglement structure
                    if self.entanglement_type == "linear":
                        for i in range(self.n_qubits - 1):
                            qml.CNOT(wires=[i, i+1])
                    elif self.entanglement_type == "circular":
                        for i in range(self.n_qubits):
                            qml.CNOT(wires=[i, (i+1) % self.n_qubits])
                        
            # Measure expectation values of PauliZ on all qubits
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        # 2. Determine VQC weights shape
        if self.ansatz_type == "strongly_entangling":
            self.weight_shapes = {"weights": (self.n_vqc_layers, self.n_qubits, 3)}
        elif self.ansatz_type == "basic":
            self.weight_shapes = {"weights": (self.n_vqc_layers, self.n_qubits)}
        elif self.ansatz_type == "manual":
            self.weight_shapes = {"weights": (self.n_vqc_layers, self.n_qubits, 3)}
        else:
            self.weight_shapes = {"weights": (self.n_vqc_layers, self.n_qubits, 3)}

        # Wrap in PennyLane TorchLayer
        self.vqc_layer = qml.qnn.TorchLayer(vqc_circuit, self.weight_shapes)

        # 3. Build neural network modules based on positioning
        if self.vqc_position == "input":
            # Input -> VQC -> Classical MLP
            # Note: layers parameter should specify: [n_qubits, hidden1, ..., 1]
            self.classical_mlp = nn.ModuleList()
            mlp_layers = [self.n_qubits] + layers[1:]
            for i in range(len(mlp_layers) - 1):
                self.classical_mlp.append(nn.Linear(mlp_layers[i], mlp_layers[i+1]))
                
        elif self.vqc_position == "hidden":
            # Input -> Classical MLP (to size n_qubits) -> VQC -> Classical MLP -> Output
            # Let's say inputs (2) -> hidden layers -> n_qubits
            self.pre_mlp = nn.ModuleList()
            pre_layers = [2] + layers[1:-1] + [self.n_qubits]
            for i in range(len(pre_layers) - 1):
                self.pre_mlp.append(nn.Linear(pre_layers[i], pre_layers[i+1]))
            
            self.post_mlp = nn.ModuleList()
            post_layers = [self.n_qubits] + [layers[-1]]
            for i in range(len(post_layers) - 1):
                self.post_mlp.append(nn.Linear(post_layers[i], post_layers[i+1]))

        elif self.vqc_position == "output":
            # Input -> Classical MLP -> VQC -> Output Linear Layer
            self.pre_mlp = nn.ModuleList()
            pre_layers = [2] + layers[1:-1] + [self.n_qubits]
            for i in range(len(pre_layers) - 1):
                self.pre_mlp.append(nn.Linear(pre_layers[i], pre_layers[i+1]))
                
            self.final_linear = nn.Linear(self.n_qubits, layers[-1])

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        
        if self.vqc_position == "input":
            # Apply VQC layer. We need to pass row by row or let TorchLayer handle batching.
            # TorchLayer handles batch inputs of shape (batch, n_inputs)
            vqc_out = self.vqc_layer(inputs)
            out = vqc_out
            for i, layer in enumerate(self.classical_mlp):
                out = layer(out)
                if i < len(self.classical_mlp) - 1:
                    out = self.activation(out)
            return out
            
        elif self.vqc_position == "hidden":
            out = inputs
            for i, layer in enumerate(self.pre_mlp):
                out = layer(out)
                out = self.activation(out)
            
            # Pass through VQC layer
            vqc_out = self.vqc_layer(out)
            
            # Pass through post MLP
            out = vqc_out
            for i, layer in enumerate(self.post_mlp):
                out = layer(out)
                if i < len(self.post_mlp) - 1:
                    out = self.activation(out)
            return out
            
        elif self.vqc_position == "output":
            out = inputs
            for i, layer in enumerate(self.pre_mlp):
                out = layer(out)
                out = self.activation(out)
            
            # Pass through VQC layer
            vqc_out = self.vqc_layer(out)
            
            # Map expectation values to final prediction u
            out = self.final_linear(vqc_out)
            return out
