import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_default_transform():
    return transforms.ToTensor()


def add_label_noise(labels: torch.Tensor, noise_rate: float, seed: int, num_classes: int = 10):
    """
    Random label noise: for a fraction noise_rate of samples, replace label with a random *different* label.
    Returns:
      noisy_labels (Tensor),
      is_noisy_mask (Bool Tensor)
    """
    if noise_rate <= 0.0:
        return labels.clone(), torch.zeros_like(labels, dtype=torch.bool)

    g = torch.Generator().manual_seed(seed)
    n = labels.numel()
    k = int(round(noise_rate * n))

    perm = torch.randperm(n, generator=g)
    noisy_idx = perm[:k]

    noisy_labels = labels.clone()
    is_noisy = torch.zeros(n, dtype=torch.bool)

    # sample random labels and ensure they differ from original
    rand = torch.randint(low=0, high=num_classes, size=(k,), generator=g)
    orig = noisy_labels[noisy_idx]
    rand = torch.where(rand == orig, (rand + 1) % num_classes, rand)

    noisy_labels[noisy_idx] = rand
    is_noisy[noisy_idx] = True
    return noisy_labels, is_noisy


def get_dataloaders(batch_size: int, train_subset: int, val_subset: int, test_subset: int, seed: int, noise_rate: float):
    tfm = get_default_transform()

    train_full = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_full = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)

    total_train = len(train_full)
    total_test = len(test_full)
    if train_subset + val_subset > total_train:
        # keep val_subset size, shrink train_subset to fit available data
        train_subset = max(total_train - val_subset, 0)
    if test_subset > total_test:
        test_subset = total_test

    g = torch.Generator().manual_seed(seed)

    idx = torch.randperm(len(train_full), generator=g)[: train_subset + val_subset].tolist()
    train_idx, val_idx = idx[:train_subset], idx[train_subset:]

    test_idx = torch.randperm(len(test_full), generator=g)[:test_subset].tolist()

    # Build subsets
    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(train_full, val_idx)
    test_ds = Subset(test_full, test_idx)

    # Apply noise to TRAIN labels only by monkey-patching targets for the subset
    # We extract the labels for the subset, corrupt them, and store alongside indices.
    train_labels = torch.tensor([train_full.targets[i] for i in train_idx], dtype=torch.long)
    noisy_labels, is_noisy_mask = add_label_noise(train_labels, noise_rate=noise_rate, seed=seed)

    # We wrap train_ds so __getitem__ returns (x, noisy_y)
    class NoisySubset(torch.utils.data.Dataset):
        def __init__(self, subset, noisy_labels):
            self.subset = subset
            self.noisy_labels = noisy_labels

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, i):
            x, _y = self.subset[i]
            return x, int(self.noisy_labels[i])

    train_noisy_ds = NoisySubset(train_ds, noisy_labels)

    train_loader = DataLoader(train_noisy_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    train_meta = {
        "train_idx": torch.tensor(train_idx, dtype=torch.long),
        "clean_labels": train_labels.clone(),
        "noisy_labels": noisy_labels.clone(),
        "is_noisy": is_noisy_mask.clone(),
    }

    return train_loader, val_loader, test_loader, is_noisy_mask, train_meta
