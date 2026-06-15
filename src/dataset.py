import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import config

class TranslationDataset(Dataset):
    def __init__(self, data_path):
        self.data = pd.read_json(data_path, lines=True, orient='records').to_dict(orient='records')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        input_tensor = torch.tensor(self.data[idx]['zh'], dtype=torch.long)
        target_tensor = torch.tensor(self.data[idx]['en'], dtype=torch.long)
        return input_tensor, target_tensor

def get_dataloader(train=True):
    data_path = config.PROCESSED_DATA_DIR / ('index_train.json' if train else 'index_test.json')
    dataset = TranslationDataset(data_path)
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

if __name__ == "__main__":
    train_dataloader = get_dataloader()
    print(f'train_batch个数: {len(train_dataloader)}')
    test_dataloader = get_dataloader(train=False)
    print(f'test_batch个数: {len(test_dataloader)}')

    for inputs,targets in train_dataloader:
        print(inputs.shape, targets.shape)
        break