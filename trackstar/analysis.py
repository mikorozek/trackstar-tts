from pathlib import Path
import torch
import torch.nn.functional as F
import time
from torch.utils.data import DataLoader
from typing import Tuple, List

from trackstar.dataset import TextFileDataset


from .gradients import GradientCollector
from moshi.models.tts import TTSModel


class InfluenceAnalyzer:
    def __init__(self, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self.collector = GradientCollector(device)

    def _get_gradient_for_text(
        self, tts_model: TTSModel, text: str, voice_path: Path
    ) -> torch.Tensor | None:
        self.collector.reset()
        entries = tts_model.prepare_script([text], padding_between=1)
        condition_attributes = tts_model.make_condition_attributes(
            [voice_path], cfg_coef=None
        )

        try:
            tts_model.generate(
                [entries], [condition_attributes], gradient_accumulator=self.collector
            )
        except Exception as e:
            print(f"Error while generating text: '{text}': {e}")
            return None

        return self.collector.get_gradient()

    def find_influence(
        self,
        tts_model: TTSModel,
        query_text: str,
        training_filepath: str,
        voice_path: Path,
        batch_size: int = 1,
    ) -> List[Tuple[float, str]]:
        print("start")
        start_time = time.time()
        grad_query = self._get_gradient_for_text(tts_model, query_text, voice_path)

        if grad_query is None:
            print("Error: unable to collect the gradient for query. Stopping.")
            return []

        grad_query_flat = grad_query.flatten()
        print(f"Grad for query collected in {time.time() - start_time:.2f}s")

        print(f"Scanning the training dataset: {training_filepath}")

        dataset = TextFileDataset(training_filepath)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        influence_scores = []
        start_scan = time.time()
        for train_text in loader:
            grad_train_i = self._get_gradient_for_text(
                tts_model, train_text, voice_path
            )
            if grad_train_i is None:
                print(f"Omitting sample: {train_text}")
                continue

            # tutaj należy policzyć z random projection matrix itp itp

            score = F.cosine_similarity(grad_query_flat, grad_train_i.flatten(), dim=0)

            influence_scores.append((score.item(), train_text))
            print(f"Score: {score.item():.4f} | Text: {train_text[:50]}...")

        scan_time = time.time() - start_scan
        print(f"Dataset scan done in {scan_time:.2f}s.")
        influence_scores.sort(key=lambda x: x[0], reverse=True)
        return influence_scores
