# Adapted from SDT. Only the trajectory loss is used here.
import torch
import numpy as np

"""pen moving prediction and pen state classification losses"""
def get_pen_loss(z_pi, z_mu1, z_mu2, z_sigma1, z_sigma2, z_corr, z_pen_logits, x1_data, x2_data,
                 pen_data):
    result0 = tf_2d_normal(x1_data, x2_data, z_mu1, z_mu2, z_sigma1, z_sigma2, z_corr)
    epsilon = 1e-10
    # result1 is the loss wrt pen offset
    result1 = torch.multiply(result0, z_pi)
    result1 = torch.sum(result1, 1, keepdims=True)
    result1 = - torch.log(result1 + epsilon)  # avoid log(0)

    fs = 1.0 - pen_data[:, 2]  # use training data for this
    fs = fs.reshape(-1, 1)
    # Zero out loss terms beyond N_s, the last actual stroke
    result1 = torch.multiply(result1, fs)
    loss_fn = torch.nn.CrossEntropyLoss()
    result2 = loss_fn(z_pen_logits, torch.argmax(pen_data, -1))
    return result1, result2 # result1: pen offset loss, result2: category loss

"""Normal distribution"""
def tf_2d_normal(x1, x2, mu1, mu2, s1, s2, rho):
    s1 = torch.clip(s1, 1e-6, 500.0)
    s2 = torch.clip(s2, 1e-6, 500.0)

    norm1 = torch.subtract(x1, mu1)  # Returns x1-mu1 element-wise
    norm2 = torch.subtract(x2, mu2)
    s1s2 = torch.multiply(s1, s2)

    z = (torch.square(torch.div(norm1, s1)) + torch.square(torch.div(norm2, s2)) -
         2 * torch.div(torch.multiply(rho, torch.multiply(norm1, norm2)), s1s2))
    neg_rho = torch.clip(1 - torch.square(rho), 1e-6, 1.0)
    result = torch.exp(torch.div(-z, 2 * neg_rho))
    denom = 2 * np.pi * torch.multiply(s1s2, torch.sqrt(neg_rho))
    result = torch.div(result, denom)
    return result
