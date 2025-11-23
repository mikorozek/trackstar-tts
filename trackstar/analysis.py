from pathlib import Path
import torch
import torch.nn.functional as F
import time
from torch.utils.data import DataLoader
from typing import Tuple, List, Dict, Any

from trackstar.dataset import TextFileDataset
from trackstar.projection import BasicProjector, ProjectionType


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

        backbone_gradient = self.collector.get_backbone_gradient()
        depformer_gradient = self.collector.get_depformer_gradient()

        all_grads = [backbone_gradient, depformer_gradient]

        valid_grads = [g for g in all_grads if g is not None]

        if not valid_grads:
            return None

        final_grad = torch.cat(valid_grads)

        norm = torch.linalg.vector_norm(final_grad.float())
        normalized_grad = final_grad / (norm + 1e-8)

        return normalized_grad

    def analyze_and_save_projections(
        self,
        tts_model: TTSModel,
        data_filepath: str,
        voice_path: Path,
        output_path: str,
        proj_dim: int = 2048,
        proj_seed: int = 42,
        batch_size: int = 1,
    ):
        print("Starting analysis and saving projections...")
        start_time = time.time()

        dataset = TextFileDataset(data_filepath)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        projector = None
        all_projections = []
        all_texts = []

        for i, batch in enumerate(loader):
            text_batch = batch[0] if isinstance(batch, list) else batch

            grad = self._get_gradient_for_text(tts_model, text_batch, voice_path)
            if grad is None:
                print(f"Skipping sample due to gradient error: {text_batch[:50]}...")
                continue

            if projector is None:
                grad_dim = grad.numel()
                print(f"Initialized projector with gradient dimension: {grad_dim}")
                projector = BasicProjector(
                    grad_dim=grad_dim,
                    proj_dim=proj_dim,
                    seed=proj_seed,
                    proj_type=ProjectionType.rademacher,
                    device=self.device,
                )

            projection = projector.project(grad.unsqueeze(0), model_id=0)
            all_projections.append(projection.cpu())
            all_texts.append(text_batch)

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(loader)} batches...")

        if not all_projections:
            print("No projections were generated. Aborting save.")
            return

        projections_tensor = torch.cat(all_projections, dim=0)

        data_to_save = {
            "projections": projections_tensor,
            "texts": all_texts,
            "projection_params": {
                "grad_dim": projector.grad_dim,
                "proj_dim": projector.proj_dim,
                "seed": projector.seed,
                "proj_type": projector.proj_type.value,
            },
        }

        torch.save(data_to_save, output_path)
        total_time = time.time() - start_time
        print(
            f"Saved {len(all_texts)} projections to {output_path} in {total_time:.2f}s."
        )

    def find_influence_from_precomputed(
        self,
        tts_model: TTSModel,
        query_text: str,
        voice_path: Path,
        precomputed_path: str,
    ) -> List[Tuple[float, str]]:
        print(f"Loading precomputed projections from {precomputed_path}...")
        saved_data = torch.load(precomputed_path, map_location=self.device)

        proj_params = saved_data["projection_params"]
        precomputed_projections = saved_data["projections"].to(self.device)
        texts = saved_data["texts"]

        print("Calculating gradient for query text...")
        grad_query = self._get_gradient_for_text(tts_model, query_text, voice_path)
        if grad_query is None:
            print("Error: unable to collect the gradient for query. Stopping.")
            return []

        projector = BasicProjector(
            grad_dim=proj_params["grad_dim"],
            proj_dim=proj_params["proj_dim"],
            seed=proj_params["seed"],
            proj_type=ProjectionType(proj_params["proj_type"]),
            device=self.device,
        )

        # Project the query gradient
        projected_query = projector.project(grad_query.unsqueeze(0), model_id=0)

        print("Calculating cosine similarity against precomputed projections...")
        # Normalize vectors for cosine similarity
        projected_query_norm = F.normalize(projected_query, p=2, dim=1)
        precomputed_projections_norm = F.normalize(precomputed_projections, p=2, dim=1)

        # Compute scores
        scores = (projected_query_norm @ precomputed_projections_norm.T).squeeze(0)

        influence_scores = list(zip(scores.cpu().tolist(), texts))
        influence_scores.sort(key=lambda x: x[0], reverse=True)

        print("Top 5 most influential samples:")
        for score, text in influence_scores[:5]:
            print(f"Score: {score:.4f} | Text: {text[:100]}...")

        return influence_scores

    def find_influence(
        self,
        tts_model: TTSModel,
        query_text: str,
        data_filepath: str,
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

        print(f"Scanning the training dataset: {data_filepath}")

        dataset = TextFileDataset(data_filepath)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        influence_scores = []
        start_scan = time.time()
        for train_text_batch in loader:
            # Assuming loader returns a list of strings
            train_text = (
                train_text_batch[0]
                if isinstance(train_text_batch, list)
                else train_text_batch
            )

            grad_train_i = self._get_gradient_for_text(
                tts_model, train_text, voice_path
            )
            if grad_train_i is None:
                print(f"Omitting sample: {train_text}")
                continue

            score = F.cosine_similarity(grad_query_flat, grad_train_i.flatten(), dim=0)

            influence_scores.append((score.item(), train_text))
            print(f"Score: {score.item():.4f} | Text: {train_text[:50]}...")

        scan_time = time.time() - start_scan
        print(f"Dataset scan done in {scan_time:.2f}s.")
        influence_scores.sort(key=lambda x: x[0], reverse=True)
        return influence_scores
