from torch.utils.data import Dataset


class TextFileDataset(Dataset):
    def __init__(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            self.lines = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, index):
        return self.lines[index]
