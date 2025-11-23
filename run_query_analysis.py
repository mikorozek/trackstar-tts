
import argparse
from pathlib import Path
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import DEFAULT_DSM_TTS_REPO, DEFAULT_DSM_TTS_VOICE_REPO, TTSModel
from trackstar.analysis import InfluenceAnalyzer


def main():
    parser = argparse.ArgumentParser(
        description="Find influential samples for a query using precomputed projections."
    )
    parser.add_argument(
        "--query-text", 
        type=str, 
        required=True, 
        help="The text query to analyze."
    )
    parser.add_argument(
        "--precomputed-path", 
        type=str, 
        required=True, 
        help="Path to the .pt file containing precomputed projections and data."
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

    print(f"Analyzing query: '{args.query_text}'")
    
    analyzer.find_influence_from_precomputed(
        tts_model=tts_model,
        query_text=args.query_text,
        voice_path=voice_path,
        precomputed_path=args.precomputed_path,
    )

    print("\nQuery analysis complete.")


if __name__ == "__main__":
    main()
