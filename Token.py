from dataclasses import dataclass


@dataclass
class Token:
    """
    Data class representing token space requirements for decoder blocks
    and servers. This class encapsulates the logic for calculating the
    number of parameters and token buffer requirements based on the
    model configuration (precision and d_model).
    Can be updated to include more detailed (non-linear) token
    requirements as needed.
    """
    precision: int
    d_model: int
    
    def get_model_param_count(self):
        """
        Calculate the number of parameters in the model based on the
        given model dimension (d_model).
        For a typical transformer decoder block, the number of parameters
        can be approximated as:
        Self-attention parameters: 4 * d_model^2 (for Q, K, V, and
                                   output projections)
        Feed-forward parameters:   8 * d_model^2 (for the two linear
                                   layers)
        Bias parameters:           4 * d_model (for the linear layers)
        """
        return self.d_model * 4 + 4 * self.d_model**2 + 8 * self.d_model**2
    
    def kv_alloc(self, num_tokens):
        """
        Calculate the token allocation for key and value tensors based on
        the number of tokens being processed.
        Can be replaced by a more complex function if the allocation
        needs are not linear.
        """
        return 2 * num_tokens
    
    def kv_use(self, num_tokens):
        """
        Calculate the token use for key and value tensors based
        on the number of tokens being processed.
        Can be replaced by a more complex function if the usage is not
        linear.
        """
        return 2 * num_tokens
    
    def token_buffer_alloc(self, num_tokens):
        """
        Calculate the token buffer allocation based on the number of
        tokens being processed.
        Can be replaced by a more complex function if the allocation
        needs are not linear.
        """
        return num_tokens
    
    def token_buffer_use(self, num_tokens):
        """
        Calculate the token buffer use based on the number of tokens
        being processed.
        Can be replaced by a more complex function if the usage is not
        linear.
        """
        return num_tokens
    
