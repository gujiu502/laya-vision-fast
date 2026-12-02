"""Run the released model on one image and a JSON mapping of questions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def read_inputs(image, questions):
    for path, label in ((image, "Image"), (questions, "Question file")):
        if not path.is_file():
            raise ValueError(f"{label} is missing or is not a file: {path}")
    try:
        data = json.loads(questions.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Question file has invalid JSON at line {error.lineno}, column {error.colno}") from error
    if not isinstance(data, dict) or not data:
        raise ValueError("Question file must contain a nonempty mapping of questions")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "laya-vision-fast-r2")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate the image path and question JSON without loading any model")
    args = parser.parse_args(argv)
    try:
        image = args.image.resolve()
        questions = read_inputs(image, args.questions)
        if args.validate_only:
            print(json.dumps({"valid": True, "question_count": len(questions)}))
            return 0
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_dir():
            raise ValueError(f"Checkpoint directory is missing: {checkpoint}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import torch
    from expanded_laya import ExpandedLaya, vision_server

    torch.set_num_threads(4)
    with TemporaryDirectory() as work:
        with vision_server(checkpoint, Path(work)) as client:
            answer = ExpandedLaya(checkpoint, client).predict(image, questions)
    print(json.dumps(answer, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
