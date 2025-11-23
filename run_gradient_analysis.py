
import argparse
from pathlib import Path
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import DEFAULT_DSM_TTS_REPO, DEFAULT_DSM_TTS_VOICE_REPO, TTSModel
from trackstar.analysis import InfluenceAnalyzer


def main():
    parser = argparse.ArgumentParser(
        description="Run gradient analysis and save projections for a dataset."
    )
    parser.add_argument(
        "--dataset-path", 
        type=str, 
        required=True, 
        help="Path to the text file containing the dataset (one sample per line)."
    )
    parser.add_argument(
        "--output-path", 
        type=str, 
        required=True, 
        help="Path to save the output .pt file with projections."
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_DSM_TTS_REPO,
        help="HF repo for the pretrained models.",
    )
    parser.add_argument(
        "--voice-repo",
        default=DEFAULT_DSM_TTS_VOICE_REPO,
        help="HF repo for pre-computed voice embeddings.",
    )
    parser.add_argument(
        "--voice",
        default="expresso/ex03-ex01_happy_001_channel1_334s.wav",
        help="The voice to use, relative to the voice repo root.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on, defaults to 'cuda'.",
    )
    parser.add_argument(
        "--proj-dim",
        type=int,
        default=2048,
        help="Dimension of the projected space."
    )
    parser.add_argument(
        "--proj-seed",
        type=int,
        default=42,
        help="Random seed for the projection matrix."
    )
    args = parser.parse_args()

    print("Loading model...")
    checkpoint_info = CheckpointInfo.from_hf_repo(args.hf_repo)
    tts_model = TTSModel.from_checkpoint_info(
        checkpoint_info, n_q=16, temp=0.6, device=args.device
    )

    if args.voice.endswith(".safetensors"):
        voice_path = Path(args.voice)
    else:
        voice_path = tts_model.get_voice_path(args.voice)

    analyzer = InfluenceAnalyzer(device=args.device)

    analyzer.analyze_and_save_projections(
        tts_model=tts_model,
        data_filepath=args.dataset_path,
        voice_path=voice_path,
        output_path=args.output_path,
        proj_dim=args.proj_dim,
        proj_seed=args.proj_seed,
    )

    print("Analysis complete. Projections saved.")


if __name__ == "__main__":
    main()
