import numpy as np
from .base import Criterion
from .activations import LogSoftmax


class MSELoss(Criterion):
    """
    Mean squared error criterion
    """
    def compute_output(self, input: np.ndarray, target: np.ndarray) -> float:
        """
        :param input: array of size (batch_size, *)
        :param target:  array of size (batch_size, *)
        :return: loss value
        """
        assert input.shape == target.shape, 'input and target shapes not matching'
        batch_size= input.shape[0]
        loss= np.mean((input - target) ** 2)
        return loss

    def compute_grad_input(self, input: np.ndarray, target: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, *)
        :param target:  array of size (batch_size, *)
        :return: array of size (batch_size, *)
        """
        assert input.shape == target.shape, 'input and target shapes not matching'
        batch_size= input.shape[0]
        total_elements= np.prod(input.shape)
        grad_input= 2*(input - target)/total_elements
        return grad_input


class CrossEntropyLoss(Criterion):
    """
    Cross-entropy criterion over distribution logits
    """
    def __init__(self):
        super().__init__()
        self.log_softmax = LogSoftmax()

    def compute_output(self, input: np.ndarray, target: np.ndarray) -> float:
        """
        :param input: logits array of size (batch_size, num_classes)
        :param target: labels array of size (batch_size, )
        :return: loss value
        """
        batch_size= input.shape[0]
        num_classes = input.shape[1]
        
        self.log_probs = self.log_softmax(input)
        target_mask= np.eye(num_classes)[target]
        log_probs_for_target = np.sum(self.log_probs*target_mask, axis=1)

        loss = -np.mean(log_probs_for_target)
        return loss

    def compute_grad_input(self, input: np.ndarray, target: np.ndarray) -> np.ndarray:
        """
        :param input: logits array of size (batch_size, num_classes)
        :param target: labels array of size (batch_size, )
        :return: array of size (batch_size, num_classes)
        """
        batch_size= input.shape[0]
        num_classes=input.shape[1]
        
        if self.log_probs is None:
            self.log_probs= self.log_softmax(input)
        
        softmax = np.exp(self.log_probs)
        
        target_one_hot= np.eye(num_classes)[target]
        grad_input= (softmax - target_one_hot)/batch_size
        
        return grad_input
