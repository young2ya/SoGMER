"""Training and evaluation entry point for SoGMER."""

import numpy as np
import pandas as pd
import argparse
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils import *
from data_loader import *
from models import *
from train import *
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

parser = argparse.ArgumentParser(description="SSL_Bearing")

# Runtime / hardware
parser.add_argument('--gpu-id', default='0', type=int)
parser.add_argument('--local-rank', type=int, default=-1)
parser.add_argument('--num-workers', default=0, type=int)
parser.add_argument('--no-progress', action='store_true')

# Experiment
parser.add_argument('--dataset', default='hust', type=str,
                    choices=['slra', 'cwru', 'hust', 'pu'])
parser.add_argument('--model', default='cnn', type=str, choices=['cnn', 'wrn'])
parser.add_argument('--ex-epochs', default=10, type=int)  # number of repeated runs
parser.add_argument('--epochs', default=1000, type=int)
parser.add_argument('--train-iteration', default=64, type=int)  # steps per epoch

# Ablation
parser.add_argument('--no-mask-aug', action='store_true')
parser.add_argument('--no-mixup', action='store_true')

parser.add_argument('--no-triplet', action='store_true')
parser.add_argument('--no-entropy', action='store_true')

parser.add_argument('--n-aug', default=2, type=int)

# Loss and augmentation
parser.add_argument('--reg-weight', default=1.0, type=float)
parser.add_argument('--mask-ratio', default=0.1, type=float)

# Optimization
parser.add_argument('--lr', default=0.03, type=float)
parser.add_argument('--wdecay', default=5e-4, type=float)
parser.add_argument('--ema-decay', default=0.999, type=float)
parser.add_argument('--nesterov', action='store_true', default=True)
parser.add_argument('--use-ema', action='store_true', default=True)

# Data
parser.add_argument('--num-labeled', type=int, default=10)
parser.add_argument('--train-batch-size', default=8, type=int)
parser.add_argument('--batch-size', type=int, default=256)
parser.add_argument('--each-data-num', type=int, default=6)
parser.add_argument('--threshold', type=float, default=0.95)

parser.add_argument('--margin', type=float, default=1.0)

parser.add_argument('--patience-limit', '--pl', default=20, type=int)
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--tag', default='', type=str)

args = parser.parse_args()

def main():
    if args.local_rank == -1:
        device = torch.device('cuda', args.gpu_id)
        args.world_size = 1
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.world_size = torch.distributed.get_world_size()
        args.n_gpu = 1

    args.device = device

    Test_acc = np.zeros((args.ex_epochs, 2))

    if args.dataset == 'slra':
        data_path = './STFT_64'
        args.num_classes = 7
        args.val_num = 1000
    elif args.dataset == 'cwru':
        data_path = './CWRU_64'
        args.num_classes = 10
        args.val_num = 200
    elif args.dataset == 'hust':
        data_path = './HUST_64'
        args.num_classes = 7
        args.val_num = 200
    elif args.dataset == 'pu':
        data_path = './PU_64'
        args.num_classes = 3
        args.val_num = 1000
        
    args.lab_mask = args.unlab_mask = round(args.mask_ratio * 64)

    path_list = [os.path.join(data_path, f_name) for f_name in os.listdir(data_path)]

    for i in range(args.ex_epochs):
        print(f"repeat experiment: {i + 1}")

        if args.seed is not None:
            set_seed(args)

        trainset, unlabelset, valset, testset = get_data(args, path_list)

        train_loader = DataLoader(trainset, batch_size=args.train_batch_size, shuffle=True, drop_last=True,
                                  num_workers=args.num_workers)
        val_loader = DataLoader(valset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers)
        test_loader = DataLoader(testset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
        unlabeled_loader = DataLoader(unlabelset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                      num_workers=args.num_workers)

        if args.local_rank == 0:
            torch.distributed.barrier()

        model = create_model(args)

        if args.local_rank == 0:
            torch.distributed.barrier()

        no_decay = ['bias', 'bn']
        grouped_parameters = [
            {'params': [p for n, p in model.named_parameters() if not any(
                nd in n for nd in no_decay)], 'weight_decay': args.wdecay},
            {'params': [p for n, p in model.named_parameters() if any(
                nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]

        if args.use_ema:
            ema_model = ModelEMA(args, model, args.ema_decay)

        optimizer = optim.SGD(grouped_parameters, lr=args.lr, momentum=0.9, nesterov=args.nesterov)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        if args.local_rank != -1:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[args.local_rank],
                output_device=args.local_rank, find_unused_parameters=True)

        patience_check = 0
        Proposed_train(args, train_loader, unlabeled_loader, val_loader, model, optimizer, scheduler, ema_model,
                       patience_check)

        model.load_state_dict(
            torch.load(f'./result/{run_id(args)}.pth', weights_only=True))
        test_loss, test_acc, test_f1 = test(args, test_loader, model)

        Test_acc[i][0] = test_acc
        Test_acc[i][1] = test_f1
        print(f"Test acc: {test_acc} | Macro-F1: {test_f1}")

        if args.dataset == 'slra':
            bearing_tsne(args, test_loader, model, i)
        elif args.dataset == 'cwru':
            cwru_tsne(args, test_loader, model, i)
        elif args.dataset == 'hust':
            hust_tsne(args, test_loader, model, i)
        elif args.dataset == 'pu':
            pu_tsne(args, test_loader, model, i)

        if args.seed is not None:
            args.seed = args.seed + 1

    Test_acc = pd.DataFrame(Test_acc, columns=['Accuracy', 'Macro-F1'])
    Test_acc.to_csv(f'./result/{run_id(args)}_result.csv', index=False)

    print('end')


if __name__ == '__main__':
    main()
