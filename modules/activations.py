import numpy as np
from .base import Module
from scipy.special import logsumexp

class ReLU(Module):
    """
    Applies element-wise ReLU function
    """
    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :return: array of the same size
        """
        self.input=input
        return np.maximum(0, input)

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :param grad_output: array of the same size
        :return: array of the same size
        """
        return grad_output*(input > 0).astype(np.float32)


class Sigmoid(Module):
    """
    Applies element-wise sigmoid function
    """
    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :return: array of the same size
        """
        self.input= input
        output= 1/(1+np.exp(-input))
        return output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of an arbitrary size
        :param grad_output: array of the same size
        :return: array of the same size
        """
        sigmoid_x = 1/ (1+np.exp(-input))
        return grad_output*sigmoid_x*(1- sigmoid_x)


class Softmax(Module):
    """
    Applies Softmax operator over the last dimension
    """
    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :return: array of the same size
        """
        self.input=input
        shifted_input= input-np.max(input, axis=-1, keepdims=True)
        exp_input= np.exp(shifted_input)
        output = exp_input/np.sum(exp_input, axis=-1, keepdims=True)
        
        return output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :param grad_output: array of the same size
        :return: array of the same size
        """
        shifted_input = input- np.max(input, axis=-1, keepdims=True)
        exp_input= np.exp(shifted_input)
        softmax_output = exp_input/np.sum(exp_input, axis=-1, keepdims=True)
        sum_term= np.sum(grad_output * softmax_output, axis=-1, keepdims=True)
        grad_input= softmax_output*(grad_output-sum_term)
        
        return grad_input


class LogSoftmax(Module):
    """
    Applies LogSoftmax operator over the last dimension
    """
    def compute_output(self, input: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :return: array of the same size
        """
        self.input = input
        log_sum_exp = logsumexp(input, axis=-1, keepdims=True)
        output = input - log_sum_exp
        
        return output

    def compute_grad_input(self, input: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
        """
        :param input: array of size (batch_size, num_classes)
        :param grad_output: array of the same size
        :return: array of the same size
        """
        shifted_input= input-np.max(input, axis=-1, keepdims=True)
        exp_input= np.exp(shifted_input)
        softmax_output= exp_input /np.sum(exp_input, axis=-1, keepdims=True)
        
        sum_term=np.sum(grad_output, axis=-1, keepdims=True)
        grad_input= grad_output-softmax_output*sum_term
        
        return grad_input
