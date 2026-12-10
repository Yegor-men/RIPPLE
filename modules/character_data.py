"""RGB character datasets with stable class IDs across training and inspection."""
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def experiment_folder(name):
    folders = {'MNIST': 'MNIST', 'Omniglot': 'omniglot'}
    if name not in folders:
        raise ValueError(f'Unknown character dataset {name!r}')
    return PROJECT_ROOT / folders[name]


def within_class_split(targets, train):
    """Hold out every fifth example within each class, keeping class IDs identical."""
    targets = torch.as_tensor(targets, dtype=torch.long)
    selected = []
    for label in targets.unique(sorted=True):
        indices = (targets == label).nonzero().flatten()
        held_out = torch.arange(len(indices)) % 5 == 0
        selected.append(indices[~held_out if train else held_out])
    return torch.cat(selected).sort().values


class CharacterImages(Dataset):
    """MNIST official split or Omniglot background characters with held-out drawings."""
    def __init__(self, name='MNIST', train=True, root=PROJECT_ROOT/'data', channels=3, download=True):
        self.name = name
        transform = transforms.Compose([transforms.Grayscale(channels), transforms.ToTensor()])
        if name == 'MNIST':
            self.dataset = datasets.MNIST(str(root), train=train, download=download, transform=transform)
            self.indices = torch.arange(len(self.dataset))
            self.targets = self.dataset.targets.clone()
            self.class_names = [str(label) for label in range(10)]
            self.split_description = 'official MNIST training/test examples'
        elif name == 'Omniglot':
            self.dataset = datasets.Omniglot(str(root), background=True, download=download, transform=transform)
            self.class_names = sorted(self.dataset._characters)
            ids = {name:index for index,name in enumerate(self.class_names)}
            entries = sorted((ids[self.dataset._characters[label]],filename,index)
                             for index,(filename,label) in enumerate(self.dataset._flat_character_images))
            targets = torch.tensor([label for label,_,_ in entries])
            selected = within_class_split(targets, train)
            self.indices = torch.tensor([index for _,_,index in entries])[selected]
            self.targets = targets[selected]
            self.split_description = 'background character IDs; 16 train and 4 held-out drawings per character'
        else:
            raise ValueError(f'Unknown character dataset {name!r}')
        self.num_classes = len(self.class_names)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image,_ = self.dataset[int(self.indices[index])]
        return image,int(self.targets[index])
