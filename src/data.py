import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42

# srednia i odchylenie kanalow rgb liczone tylko na zbiorze treningowym
# wartosci z notebooka 01_dane (funkcja oblicz_mean_std)
MEAN = (0.3437, 0.3797, 0.4076)
STD = (0.2026, 0.1372, 0.1158)


def ustaw_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class LosowyObrot90:
    # obrot o 0, 90, 180 albo 270 stopni
    def __call__(self, obraz):
        k = int(torch.randint(0, 4, (1,)))
        return torch.rot90(obraz, k, dims=[1, 2])


def podziel_indeksy(liczba_zdjec, seed=SEED):
    # podzial 70 / 15 / 15
    generator = torch.Generator().manual_seed(seed)
    indeksy = torch.randperm(liczba_zdjec, generator=generator).tolist()

    n_train = int(0.70 * liczba_zdjec)
    n_val = int(0.15 * liczba_zdjec)

    idx_train = indeksy[:n_train]
    idx_val = indeksy[n_train:n_train + n_val]
    idx_test = indeksy[n_train + n_val:]
    return idx_train, idx_val, idx_test


def oblicz_mean_std(root="data"):
    dataset = datasets.EuroSAT(root=root, download=True, transform=transforms.ToTensor())
    idx_train, _, _ = podziel_indeksy(len(dataset))
    loader = DataLoader(Subset(dataset, idx_train), batch_size=256, shuffle=False)

    suma = torch.zeros(3, dtype=torch.float64)
    suma_kwadratow = torch.zeros(3, dtype=torch.float64)
    liczba_pikseli = 0

    for obrazy, _ in loader:
        obrazy = obrazy.double()
        suma += obrazy.sum(dim=[0, 2, 3])
        suma_kwadratow += (obrazy ** 2).sum(dim=[0, 2, 3])
        liczba_pikseli += obrazy.shape[0] * obrazy.shape[2] * obrazy.shape[3]

    mean = suma / liczba_pikseli
    std = torch.sqrt(suma_kwadratow / liczba_pikseli - mean ** 2)
    return tuple(round(x, 4) for x in mean.tolist()), tuple(round(x, 4) for x in std.tolist())


def get_dataloaders(batch_size=64, augment=True, root="data"):
    """zwraca: train_loader, val_loader, test_loader, class_names"""
    if MEAN is None or STD is None:
        raise ValueError("uzupelnij MEAN i STD w src/data.py (notebook 01_dane)")

    transform_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    if augment:
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            LosowyObrot90(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        transform_train = transform_eval

    # dwa razy ten sam zbior, rozne transformacje
    dataset_train = datasets.EuroSAT(root=root, download=True, transform=transform_train)
    dataset_eval = datasets.EuroSAT(root=root, download=True, transform=transform_eval)

    idx_train, idx_val, idx_test = podziel_indeksy(len(dataset_eval))

    zbior_train = Subset(dataset_train, idx_train)
    zbior_val = Subset(dataset_eval, idx_val)
    zbior_test = Subset(dataset_eval, idx_test)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(zbior_train, batch_size=batch_size, shuffle=True,
                              num_workers=2, generator=generator)
    val_loader = DataLoader(zbior_val, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(zbior_test, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, dataset_eval.classes
