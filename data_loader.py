"""Data loading and augmentation."""

import os
import random
import numpy as np

import torch
import torchvision.transforms as tr
from torch.utils.data import Dataset


def npz_Loader_balanced(folder_path, each_num):
    """Load a fixed number of randomly selected .npz files from a folder."""
    file_names = [os.path.join(folder_path, file) for file in os.listdir(folder_path) if file.endswith(".npz")]
    file_names = random.sample(file_names, each_num)

    npy_list = []
    label_list = []
    for file_name in file_names:
        npz = np.load(file_name)
        X = npz['x']
        y = npz['y']

        npy_list.append(X)
        label_list.append(y)

    npy_arr = np.vstack(npy_list)
    label_arr = np.hstack(label_list)

    return npy_arr, label_arr

def npz_Loader(folder_path):
    """Load all .npz files in a folder."""
    file_names = [os.path.join(folder_path, file) for file in os.listdir(folder_path) if file.endswith(".npz")]

    npy_list = []
    label_list = []
    for file_name in file_names:
        npz = np.load(file_name)
        x = npz['x']
        y = npz['y']

        npy_list.append(x)
        label_list.append(y)

    npy_arr = np.vstack(npy_list)
    label_arr = np.hstack(label_list)
    return npy_arr, label_arr


def slice_data(args, data_dict, label_dict):
    """Split each class into train/test/val/unlabeled sets."""
    train_data, test_data, val_data, unlabel_data, train_label, test_label, val_label, unlabel_label = [{} for i in range(8)]

    unlab_start = args.num_labeled + args.val_num * 2
    for key in data_dict.keys():
        x = data_dict[key]
        y = label_dict[key]

        train_data[key] = x[:args.num_labeled]
        test_data[key] = x[args.num_labeled:args.num_labeled+args.val_num]
        val_data[key] = x[args.num_labeled+args.val_num:unlab_start]

        train_label[key] = y[:args.num_labeled]
        test_label[key] = y[args.num_labeled:args.num_labeled+args.val_num]
        val_label[key] = y[args.num_labeled+args.val_num:unlab_start]

        unlabel_data[key] = x[unlab_start:]
        unlabel_label[key] = y[unlab_start:]

    return (train_data, test_data, val_data, unlabel_data, train_label, test_label, val_label, unlabel_label)


def load_npz_files(args, folder_path_list):
    """Load the data of each class folder."""
    arr_dict = {}
    label_dict = {}

    for folder_path in folder_path_list:
        bearing_type = os.path.basename(folder_path)
        print(f"Loading bearing type: {bearing_type}...")

        if args.dataset == 'slra':
            X_arr, y_arr = npz_Loader_balanced(folder_path, args.each_data_num)
        else:
            X_arr, y_arr = npz_Loader(folder_path)

        arr_dict[bearing_type] = X_arr
        label_dict[bearing_type] = y_arr

    return arr_dict, label_dict

def concat_data(X_dict, y_dict):
    """Concatenate all classes and add a channel dimension."""
    X_concat = np.concatenate(list(X_dict.values()), axis=0)
    y_concat = np.concatenate(list(y_dict.values()), axis=0)

    X_concat = X_concat[..., np.newaxis]
    return X_concat, y_concat


def get_global_mean_std(X_train, X_unlab):
    """Global mean and std of the training data."""
    X_all = np.concatenate([X_train, X_unlab], axis=0)

    X_2d = X_all[..., 0]

    mean = np.mean(X_2d)
    std = np.std(X_2d)
    return mean, std


class BearingDataset(Dataset):
    """Bearing spectrogram dataset."""

    def __init__(self, x_data, y_data, transform=None):
        self.x_data = torch.FloatTensor(x_data).permute(0, 3, 2, 1)
        self.y_data = torch.LongTensor(y_data)
        self.transform = transform
        self.len = len(y_data)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        x = self.x_data[idx]
        y = self.y_data[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


class AddGaussianNoise(object):
    """Additive Gaussian noise."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        noise = torch.randn_like(x) * self.std + self.mean
        return x + noise


class SpecTimeMask(object):
    """Time-axis masking."""

    def __init__(self, time_mask_param, num_masks=1, fill_value=0.0):
        self.time_mask_param = time_mask_param
        self.num_masks = num_masks
        self.fill_value = fill_value

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        _, _, width = x.shape

        for _ in range(self.num_masks):
            mask_width = random.randint(0, self.time_mask_param)

            start = random.randint(0, max(0, width - mask_width))
            x[:, :, start: start + mask_width] = self.fill_value
        return x


class SpecFreqMask(object):
    """Frequency-axis masking."""

    def __init__(self, freq_mask_param, num_masks=1, fill_value=0.0):
        self.freq_mask_param = freq_mask_param
        self.num_masks = num_masks
        self.fill_value = fill_value

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        _, height, _ = x.shape

        for _ in range(self.num_masks):
            mask_width = random.randint(0, self.freq_mask_param)
            start = random.randint(0, max(0, height - mask_width))
            x[:, start: start + mask_width, :] = self.fill_value
        return x


class SpecAugmentMask(object):
    """Time- and frequency-axis masking."""

    def __init__(self, freq_mask_param,
                 time_mask_param,
                 num_freq_masks=1,
                 num_time_masks=1,
                 fill_value=0.0):

        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.fill_value = fill_value

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = x.shape

        for _ in range(self.num_freq_masks):
            mask_width = random.randint(0, self.freq_mask_param)
            start = random.randint(0, max(0, h - mask_width))
            x[:, start: start + mask_width, :] = self.fill_value

        for _ in range(self.num_time_masks):
            mask_width = random.randint(0, self.time_mask_param)
            start = random.randint(0, max(0, w - mask_width))
            x[:, :, start: start + mask_width] = self.fill_value

        return x


class Transform_Proposed_Multi(object):
    """Augmentation for labeled data."""

    def __init__(self, mean, std, mask, n_aug=2):
        self.n_aug = n_aug
        self.transform = tr.Compose([
            AddGaussianNoise(mean=0, std=0.01),
            SpecTimeMask(time_mask_param=mask)
        ])
        self.normalize = lambda x: (x - mean) / (std + 1e-8)

    def __call__(self, x):
        return [self.normalize(self.transform(x)) for _ in range(self.n_aug)]

class Transform_Proposed_ulb(object):
    """Augmentation for unlabeled data."""

    def __init__(self, mean, std, mask, n_aug=2):
        self.n_aug = n_aug
        self.transform = tr.Compose([
            AddGaussianNoise(mean=0, std=0.01),
            SpecAugmentMask(time_mask_param=mask, freq_mask_param=mask)
        ])

        self.normalize = lambda x: (x - mean) / (std + 1e-8)

    def __call__(self, x):
        return [self.normalize(self.transform(x)) for _ in range(self.n_aug)]

class Transform_Proposed_NoAug(object):
    """Normalization only."""

    def __init__(self, mean, std, n_aug=1):
        self.n_aug = n_aug
        self.normalize = lambda x: (x - mean) / (std + 1e-8)

    def __call__(self, x):
        return [self.normalize(x) for _ in range(self.n_aug)]

def get_transform(args, mean, std):
    """Return the labeled, unlabeled, and evaluation transforms."""
    val_transform = tr.Compose([
        tr.Normalize(mean, std)
    ])

    lab_mask = args.lab_mask
    unlab_mask = args.unlab_mask

    if getattr(args, 'no_mask_aug', False):
        return Transform_Proposed_NoAug(mean, std), Transform_Proposed_NoAug(mean, std), val_transform
    n_aug = getattr(args, 'n_aug', 2)
    return (Transform_Proposed_Multi(mean, std, lab_mask, n_aug=n_aug),
            Transform_Proposed_ulb(mean, std, unlab_mask, n_aug=n_aug),
            val_transform)


def get_data(args, path_list):
    data_dict, label_dict = load_npz_files(args, path_list)

    shuffle_data_dict, shuffle_label_dict = {}, {}
    for key in data_dict.keys():
        X = data_dict[key]
        y = label_dict[key]
        idx = np.arange(len(X))
        np.random.shuffle(idx)
        shuffle_data_dict[key] = X[idx]
        shuffle_label_dict[key] = y[idx]

    (train_data, test_data, val_data, unlabel_data,
     train_label, test_label, val_label, unlabel_label) = slice_data(args, shuffle_data_dict, shuffle_label_dict)

    X_train, y_train = concat_data(train_data, train_label)
    X_test, y_test = concat_data(test_data, test_label)
    X_val, y_val = concat_data(val_data, val_label)
    X_unlabel, y_unlabel = concat_data(unlabel_data, unlabel_label)

    mean, std = get_global_mean_std(X_train, X_unlabel)

    transform_labeled, transform_unlabeled, transform_val = get_transform(args, mean, std)

    trainset = BearingDataset(X_train, y_train, transform=transform_labeled)
    unlabelset = BearingDataset(X_unlabel, y_unlabel, transform=transform_unlabeled)
    valset = BearingDataset(X_val, y_val, transform=transform_val)
    testset = BearingDataset(X_test, y_test, transform=transform_val)
    return trainset, unlabelset, valset, testset
