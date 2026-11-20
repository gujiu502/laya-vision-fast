"""Run the released model on one image and a JSON mapping of questions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from expanded_laya import ROOT, ExpandedLaya, vision_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "laya-vision-fast-r2")
    args = parser.parse_args()
    image = args.image.resolve(strict=True)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not isinstance(questions, dict) or not questions:
        parser.error("Question file must contain a nonempty mapping of questions")
    checkpoint = args.checkpoint.resolve(strict=True)
    torch.set_num_threads(4)
    with TemporaryDirectory() as work:
        with vision_server(checkpoint, Path(work)) as client:
            answer = ExpandedLaya(checkpoint, client).predict(image, questions)
    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
