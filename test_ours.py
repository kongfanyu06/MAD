import os
import pickle
import numpy as np
import sys
from random import random

from config import get_config, activation_dict
from data_loader import get_loader
from solver_ours import Solver

import torch
import torch.nn as nn
from torch.nn import functional as F


if __name__ == '__main__':
    
    # Setting random seed
    random_name = str(random())
    random_seed = 336   
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    
    # Setting the config for each stage
    train_config = get_config(mode='train')
    dev_config = get_config(mode='dev')
    test_config = get_config(mode='test')

    if not os.path.isfile(f'checkpoints/model_{train_config.name}.std'):
        raise FileNotFoundError('Pass --name with a checkpoint trained using the MAD architecture.')

    print(train_config)

    # Creating pytorch dataloaders
    train_data_loader = get_loader(train_config, shuffle=True)
    dev_data_loader = get_loader(dev_config, shuffle=False)
    test_data_loader = get_loader(test_config, shuffle=False)

    train_config.is_train = False
    if "--explain" not in sys.argv:
        train_config.explain = True

    # Solver is a wrapper for model training and testing
    solver = Solver
    solver = solver(train_config, dev_config, test_config, train_data_loader, dev_data_loader, test_data_loader, is_train=False)

    # Build the model
    solver.build()

    # Train the model (test scores will be returned based on dev performance)
    # solver.train()
    # solver.eval_and_save_feature(mode="test", to_print=True)
    solver.eval(mode="test", to_print=True)
