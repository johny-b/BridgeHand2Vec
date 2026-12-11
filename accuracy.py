"""Calculate the accuracy of a model.

Usage: python3 accuracy.py [weights file]     (default: model.pth)
"""
import sys

from bh2vec.tools import load_model
from evaluation import eval_max_errors, eval_max_round_errors, eval_rmse, process_files

PATH = sys.argv[1] if len(sys.argv) > 1 else 'model.pth'

net = load_model(PATH)

X, Y = process_files('data/vectorsnet_test.csv')

rmse = eval_rmse(net, X, Y)
print('model: ', PATH)
print('RMSE: ', rmse, ', avg suit: ', rmse[:4].mean(), ', all: ', (rmse ** 2).mean() ** 0.5)
max05, max1, max2 = eval_max_errors(net, X, Y)
print('MAE erros---------------------------------------')
print('error <= 0.5: ', max05, ', avg suit: ', max05[:4].mean(), ', avg: ', max05.mean())
print('error <= 1: ', max1, ', avg suit: ', max1[:4].mean(), 'avg: ', max1.mean())
print('error <= 2: ', max2, ', avg suit: ', max2[:4].mean(), 'avg: ', max2.mean())
print('-----------------------------------------------')
print('rounded errors---------------------------------')
max0, max1, max2 = eval_max_round_errors(net, X, Y)
print('error == 0: ', max0, ', avg suit: ', max0[:4].mean(), ', avg: ', max0.mean())
print('error <= 1: ', max1, ', avg suit: ', max1[:4].mean(), 'avg: ', max1.mean())
print('error <= 2: ', max2, ', avg suit: ', max2[:4].mean(), 'avg: ', max2.mean())
print('-----------------------------------------------')
